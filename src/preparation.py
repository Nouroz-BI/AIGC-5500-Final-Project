'''
Reproducible duplicate handling, split validation and frozen-data exports.

Exact pixel duplicates and explicitly reviewed photographic duplicates use the
same deterministic representative rule. Unreviewed dHash matches remain unknown.
'''

# Import required libraries
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import pandas as pd

# Import shared project modules
from src.config import CLASS_NAMES, RARE_CLASS, RARE_TRAIN_CAP, SPLIT_SEED
from src.prepared_data import load_prepared_data


def file_sha256(path):
    '''Hash a file in bounded-memory chunks, including the source archive.'''

    digest = hashlib.sha256()

    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)

    return digest.hexdigest()


def object_sha256(value):
    '''Return a deterministic hash for JSON-compatible protocol records.'''

    return hashlib.sha256(
        json.dumps(value, sort_keys = True, allow_nan = False).encode()
    ).hexdigest()


def image_file_state(image_root):
    '''Detect raw-file changes during an audit/pilot run without decoding images again.'''

    root = Path(image_root)

    return {
        path.relative_to(root).as_posix(): [path.stat().st_size, path.stat().st_mtime_ns]
        for name in CLASS_NAMES
        for path in sorted((root / name).rglob('*'))
        if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    }


def code_provenance(project_root):
    '''Record Git identity and hash the source files used by preparation/pilots.'''

    root = Path(project_root)

    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd = root, text = True,
        ).strip()
        dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], cwd = root, text = True,
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = 'unavailable', None

    files = {
        f'src/{name}': file_sha256(root / 'src' / name)
        for name in (
            'config.py', 'data.py', 'evaluation.py', 'prepared_data.py', 'utils.py',
            'preparation.py', 'image_data.py', 'models.py', 'resolution_pilots.py',
        )
    }

    return {'git_commit': commit, 'git_dirty': dirty, 'source_sha256': files}


def apply_duplicate_policy(records, reviews):
    '''
    Keep the lexicographically smallest ID in each confirmed duplicate component.

    Pixel-identical groups are checked exhaustively. Visual reviews must name
    both image IDs and state duplicate or distinct; they are not inferred from
    dHash. Conflicting material labels or distinct/duplicate evidence stop work.
    '''

    lookup = {row['image_id']: row for row in records}

    if len(lookup) != len(records):
        raise ValueError('Inventory image IDs must be unique.')

    parent = {image_id: image_id for image_id in lookup}

    def find(image_id):
        while parent[image_id] != image_id:
            parent[image_id] = parent[parent[image_id]]
            image_id = parent[image_id]
        return image_id

    def join(left, right):
        if lookup[left]['label'] != lookup[right]['label']:
            raise ValueError('Confirmed duplicate images have conflicting labels; resolve first.')
        parent[find(right)] = find(left)

    # Join every exact-pixel group, independently of the optional visual shortlist
    hashes = defaultdict(list)

    for row in records:
        hashes[row['pixel_sha256']].append(row['image_id'])

    for image_ids in hashes.values():
        for image_id in image_ids[1:]:
            join(image_ids[0], image_id)

    # Bind the earlier human review decisions to the current audited image hashes
    evidence = []

    for review in reviews:
        left, right = review['left_id'], review['right_id']

        if left not in lookup or right not in lookup or left == right:
            raise ValueError('A visual review references an invalid image pair.')

        if review['decision'] not in {'duplicate', 'distinct'} or not review['reason']:
            raise ValueError('Visual reviews require an explicit decision and justification.')

        evidence.append(dict(
            review,
            left_pixel_sha256 = lookup[left]['pixel_sha256'],
            right_pixel_sha256 = lookup[right]['pixel_sha256'],
        ))

        if review['decision'] == 'duplicate':
            join(left, right)

    for review in evidence:
        if (
            review['decision'] == 'distinct'
            and find(review['left_id']) == find(review['right_id'])
        ):
            raise ValueError('Visual distinct evidence contradicts a duplicate component.')

    groups = defaultdict(list)

    for image_id in lookup:
        groups[find(image_id)].append(image_id)

    # Keep one reproducible representative per component; never delete raw files
    exclusions = []

    for image_ids in groups.values():
        retained = min(image_ids)

        for image_id in sorted(image_ids):
            if image_id == retained:
                continue

            exclusions.append({
                'image_id': image_id,
                'retained_image_id': retained,
                'class_name': CLASS_NAMES[lookup[image_id]['label']],
                'pixel_sha256': lookup[image_id]['pixel_sha256'],
                'retained_pixel_sha256': lookup[retained]['pixel_sha256'],
                'reason': 'Confirmed duplicate component; retain smallest image ID.',
            })

    excluded_ids = {row['image_id'] for row in exclusions}
    clean = [dict(row) for row in records if row['image_id'] not in excluded_ids]

    return clean, sorted(exclusions, key = lambda row: row['image_id']), evidence


def validate_partitions(records):
    '''Check natural per-class allocation, textile exclusion, identities and groups.'''

    frame = pd.DataFrame(records)

    if frame.empty or frame['image_id'].duplicated().any():
        raise ValueError('Partitions require nonempty records with unique image IDs.')

    if frame['pixel_sha256'].duplicated().any():
        raise ValueError('Confirmed exact duplicates remain in the working inventory.')

    if not frame['label'].isin(range(len(CLASS_NAMES))).all():
        raise ValueError('Partition labels differ from the shared material mapping.')

    if not frame['split'].isin(['train', 'holdout', 'val', 'test', 'excluded']).all():
        raise ValueError('Unknown partition name.')

    rare_id = CLASS_NAMES.index(RARE_CLASS)

    if not frame['is_rare'].eq(frame['label'].eq(rare_id)).all():
        raise ValueError('Rare-group flags disagree with material labels.')

    if not frame.loc[frame['split'].eq('excluded'), 'is_rare'].all():
        raise ValueError('Only surplus textile training records may use excluded.')

    # Derive count expectations from the audited class counts, not stale proposal totals
    for label in range(len(CLASS_NAMES)):
        part = frame[frame['label'].eq(label)]
        total = len(part)
        train, holdout, val = int(total * 0.60), int(total * 0.10), int(total * 0.15)
        expected = {
            'train': min(train, RARE_TRAIN_CAP) if label == rare_id else train,
            'holdout': holdout,
            'val': val,
            'test': total - train - holdout - val,
            'excluded': max(0, train - RARE_TRAIN_CAP) if label == rare_id else 0,
        }

        if total == 0 or any(
            int(part['split'].eq(name).sum()) != size for name, size in expected.items()
        ):
            raise ValueError(f'Unexpected per-class partition counts for label {label}.')

    # Validate the exact rank-based contrast membership, including deterministic ties
    for split in ('train', 'holdout', 'val', 'test'):
        part = frame[frame['split'].eq(split)]
        expected_ids = set(part.sort_values(['contrast', 'image_id']).head(
            int(len(part) * 0.20)
        )['image_id'])
        actual_ids = set(part.loc[part['low_contrast'], 'image_id'])

        if part.empty or actual_ids != expected_ids:
            raise ValueError(f'Invalid contrast group membership for {split}.')

    if frame.loc[frame['split'].eq('excluded'), 'low_contrast'].any():
        raise ValueError('Excluded records cannot enter contrast audit groups.')

    return frame.groupby('split').agg(
        images = ('image_id', 'size'),
        textiles = ('is_rare', 'sum'),
        low_contrast = ('low_contrast', 'sum'),
    ).reset_index()


def export_prepared(records, folder, metadata):
    '''Validate a new schema-2 handoff and refuse to overwrite a different freeze.'''

    validate_partitions(records)
    folder = Path(folder)
    frame = pd.DataFrame(records).sort_values('image_id').reset_index(drop = True)
    csv_bytes = frame.to_csv(index = False, lineterminator = '\n').encode('utf-8')
    meta = dict(metadata)
    meta.update({
        'schema_version': 2,
        'frozen': True,
        'class_names': list(CLASS_NAMES),
        'split_seed': SPLIT_SEED,
        'split_sizes': {
            split: int(frame['split'].eq(split).sum())
            for split in ('train', 'holdout', 'val', 'test')
        },
        'manifest_file_sha256': hashlib.sha256(csv_bytes).hexdigest(),
    })

    # Validate the complete temporary handoff before making its folder visible
    folder.parent.mkdir(parents = True, exist_ok = True)

    with tempfile.TemporaryDirectory(dir = folder.parent) as temporary:
        staging = Path(temporary) / 'handoff'
        staging.mkdir()
        (staging / 'manifest.csv').write_bytes(csv_bytes)
        (staging / 'metadata.json').write_text(
            json.dumps(meta, indent = 2, allow_nan = False) + '\n', encoding = 'utf-8',
        )
        load_prepared_data(staging)

        if folder.exists():
            old = load_prepared_data(folder).metadata

            if object_sha256(old) != object_sha256(meta):
                raise ValueError('A different data freeze already exists; do not overwrite it.')
        else:
            staging.rename(folder)

    return load_prepared_data(folder)


def record_preparation_in_brief(brief_path, prepared, pilot_rows, audit_summary):
    '''Append observed preparation evidence while preserving the approved budget text.'''

    path = Path(brief_path)
    begin, end = '<!-- preparation-evidence:start -->', '<!-- preparation-evidence:end -->'
    text = path.read_text(encoding = 'utf-8')
    meta = prepared.metadata
    lines = [
        begin,
        '## Preparation evidence recorded before main comparisons',
        '',
        'The proposed counts above are retained as historical planning values. '
        'The observed counts below follow the same split proportions and textile cap '
        'after documented duplicate exclusions; budgets and rewards are unchanged.',
        '',
        '| Split | Observed images |',
        '|---|---:|',
    ]
    lines.extend(f'| {name} | {size} |' for name, size in meta['split_sizes'].items())
    lines.extend([
        '',
        f'Selected resolution: **{meta["image_size"]} × {meta["image_size"]}**.',
        f'Manifest SHA-256: `{meta["manifest_file_sha256"]}`.',
        f'Source archive SHA-256: `{meta["source"]["archive_sha256"]}`.',
        '',
        '| Pilot size | Best validation macro F1 | Textile recall | Epoch-loop seconds |',
        '|---|---:|---:|---:|',
    ])

    for row in pilot_rows:
        lines.append(
            f'| {row["image_size"]} | {row["macro_f1"]:.6f} | '
            f'{row["textile_recall"]:.6f} | {row["elapsed_seconds"]:.3f} |'
        )

    lines.extend([
        '',
        f'Resolution rule and evidence: `{meta["resolution_decision"]["evidence_path"]}`.',
        f'Duplicate audit coverage: {audit_summary["reviewed_pairs"]} reviewed pairs; '
        f'{audit_summary["candidate_pairs"]} dHash candidates. '
        'Unreviewed candidates are unknown. Exact pixel groups were checked across '
        'the inventory; no exhaustive claim about visual duplicates is made.',
        end,
        '',
    ])
    block = '\n'.join(lines)

    if begin in text and end in text:
        prefix, tail = text.split(begin, 1)
        _, suffix = tail.split(end, 1)
        text = prefix + block + suffix.lstrip('\n')
    else:
        text = text.rstrip() + '\n\n' + block

    path.write_text(text, encoding = 'utf-8')
