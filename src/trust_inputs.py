'''Read the selected development runs without running another owner's notebook.'''

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CLASS_NAMES, TRAINING_SEEDS
from src.preparation import file_sha256, object_sha256


# Pin one reviewed export per component. Duplicate copies in handoff folders are ignored.
STUDIES = {
    'foundations': '223d9b170280de72',
    'adaptation': '97fb2041c7d85535',
    'generated_data': '493a7b9b36b1754c',
}
COMPRESSION_RUN = 'run_c1483d986a13'
COMPRESSION_METHODS = (
    'labels_only_student', 'distilled_student', 'dynamic_int8',
    'static_int8_per_tensor', 'static_int8_per_channel',
)
IMAGE_METHODS = ('scratch_cnn', 'full_depth_dependent')


def _checked_text(path, expected):
    '''Allow only Git's LF/CRLF conversion when verifying Windows text exports.'''

    content = path.read_bytes().replace(b'\r\n', b'\n')
    digests = {hashlib.sha256(data).hexdigest() for data in (
        content, content.replace(b'\n', b'\r\n'),
    )}
    if expected not in digests:
        raise ValueError(f'Unexpected file contents: {path}')


def _record(path):
    record = json.loads(path.read_text(encoding = 'utf-8'))
    digest = record.pop('payload_sha256')
    if object_sha256(record) != digest:
        raise ValueError(f'Invalid record checksum: {path}')
    return record


def aligned_logits(table, frame, split, method, seed):
    '''Restore manifest order only after checking the complete set of unique image IDs.'''

    if split not in ('holdout', 'val') or not frame['split'].eq(split).all():
        raise ValueError('Trust evaluation requires a matching development split.')

    ids = frame['image_id']
    if (not ids.is_unique or not table['image_id'].is_unique
            or set(ids) != set(table['image_id'])):
        raise ValueError(f'Prediction IDs differ from the {split} manifest.')

    ordered = table.set_index('image_id').loc[ids].reset_index()
    for key, value in [('split', split), ('seed', seed), ('model_id', method)]:
        if not ordered[key].eq(value).all():
            raise ValueError(f'Unexpected {key} in {method}, seed {seed}, {split}.')

    if not np.array_equal(ordered['y_true'], frame['label']):
        raise ValueError('Prediction labels differ from the manifest.')
    for key in ('low_contrast', 'is_rare'):
        if key in ordered and not np.array_equal(ordered[key], frame[key]):
            raise ValueError(f'Unexpected {key} membership.')

    logits = ordered[[f'logits_{i}' for i in range(len(CLASS_NAMES))]].to_numpy(float)
    if not np.isfinite(logits).all() or not np.array_equal(logits.argmax(1), ordered['y_pred']):
        raise ValueError(f'Invalid logits or decisions for {method}, seed {seed}.')
    return logits


def _study_rows(root, component, study_id, identity):
    folder = root / 'results' / component / f'study_{study_id}'
    study = json.loads((folder / 'study.json').read_text(encoding = 'utf-8'))
    signature = object_sha256(study['signature_data'])
    data = study['signature_data']['data_identity']
    if signature != study['signature'] or signature[:16] != study_id:
        raise ValueError(f'Unexpected {component} study identity.')
    if (data['manifest_file_sha256'] != identity['manifest_file_sha256']
            or data['normalization'] != identity['normalization']
            or data['class_names'] != list(CLASS_NAMES)
            or data['image_size'] != identity['image_size']):
        raise ValueError(f'Different data or preprocessing in {component}.')

    registry = pd.read_csv(folder / 'checkpoint_registry.csv')
    for entry in registry.to_dict(orient = 'records'):
        # Notebook 03 uses condition and run_id in its portable registry.
        method = entry.get('method', entry.get('condition'))
        run_dir = (root / entry['val_predictions']).parent
        run = _record(run_dir / 'run.json')
        holdout = _record(run_dir / 'holdout_export.json')
        config = run['config']
        config_hash = object_sha256(config)
        if (run['study_signature'] != signature or config['method'] != method
                or config['seed'] != entry['seed']
                or run['checkpoint_sha256'] != entry['checkpoint_sha256']
                or run['checkpoint_path'] != entry['checkpoint_path']
                or entry.get('config_sha256', config_hash) != config_hash
                or entry.get('run_signature', run['signature']) != run['signature']
                or run_dir.name != run['signature'][:16]
                or holdout['signature'] != entry['holdout_export_signature']):
            raise ValueError(f'Inconsistent registry for {run_dir}.')

        for split, record in [('holdout', holdout), ('val', run)]:
            relative = entry[f'{split}_predictions']
            if (root / relative).parent != run_dir:
                raise ValueError('Prediction and run directories differ.')
            _checked_text(root / relative, record['artifact_sha256'][relative])

        yield {
            'component': component, 'method': method, 'seed': entry['seed'],
            'run_id': run_dir.name, 'config_sha256': config_hash,
            'checkpoint_path': entry['checkpoint_path'], 'run_signature': run['signature'],
            'checkpoint_sha256': entry['checkpoint_sha256'],
            'holdout_predictions': entry['holdout_predictions'],
            'val_predictions': entry['val_predictions'],
        }


def _compression_rows(root, identity):
    folder = root / 'results' / 'compression_cost' / COMPRESSION_RUN
    protocol = folder / 'protocol.json'
    if json.loads(protocol.read_text(encoding = 'utf-8'))['data'] != identity:
        raise ValueError('Notebook 05 used a different input protocol.')

    registry = pd.read_csv(folder / 'deployment_registry.csv')
    for entry in registry.itertuples():
        if entry.method not in COMPRESSION_METHODS:
            continue
        _checked_text(protocol, entry.protocol_sha256)
        if entry.manifest_file_sha256 != identity['manifest_file_sha256']:
            raise ValueError('Unexpected compression manifest.')
        prefix = folder.relative_to(root) / f'{entry.method}_{entry.seed}'
        yield {
            'component': 'compression_cost', 'method': entry.method, 'seed': entry.seed,
            'run_id': COMPRESSION_RUN, 'config_sha256': entry.protocol_sha256,
            'checkpoint_sha256': entry.source_checkpoint_sha256,
            'artifact_sha256': entry.artifact_sha256,
            'holdout_predictions': f'{prefix.as_posix()}_holdout_predictions.csv',
            'val_predictions': f'{prefix.as_posix()}_val_predictions.csv',
        }


def read_evidence(root, frames, identity):
    '''Return one verified pair of logit arrays per fitted method and seed.'''

    root = Path(root)
    if set(frames) != {'holdout', 'val'} or set(frames['holdout'].image_id) & set(frames['val'].image_id):
        raise ValueError('Provide disjoint holdout and validation records.')
    rows = []
    for component, study_id in STUDIES.items():
        rows.extend(_study_rows(root, component, study_id, identity))
    rows.extend(_compression_rows(root, identity))

    evidence = {}
    for row in rows:
        key = row['method'], row['seed']
        if key in evidence:
            raise ValueError(f'Duplicate candidate: {key}')
        evidence[key] = {}
        row['manifest_file_sha256'] = identity['manifest_file_sha256']
        for split in ('holdout', 'val'):
            path = root / row[f'{split}_predictions']
            row[f'{split}_file_sha256'] = file_sha256(path)
            table = pd.read_csv(path)
            if row['component'] == 'compression_cost':
                # Cross-check the deployed artifact, then adapt notebook 05's column names.
                for field, expected in {
                    'run_id': row['run_id'], 'artifact_sha256': row['artifact_sha256'],
                    'protocol_sha256': row['config_sha256'],
                    'manifest_file_sha256': row['manifest_file_sha256'],
                }.items():
                    if not table[field].eq(expected).all():
                        raise ValueError(f'Inconsistent {field} in {path}.')
                table = table.rename(columns = {
                    'label': 'y_true', 'prediction': 'y_pred', 'method': 'model_id',
                    **{f'logit_{i}': f'logits_{i}' for i in range(len(CLASS_NAMES))},
                })
            evidence[key][split] = aligned_logits(table, frames[split], split, *key)

    registry = pd.DataFrame(rows)
    counts = registry.groupby('component')['method'].nunique().to_dict()
    if counts != {'foundations': 3, 'adaptation': 4, 'generated_data': 3, 'compression_cost': 5}:
        raise ValueError('Incomplete method coverage across the four studies.')
    for method in set(registry.method).union(IMAGE_METHODS):
        if set(registry.loc[registry.method == method, 'seed']) != set(TRAINING_SEEDS):
            raise ValueError(f'Missing or unexpected seed for {method}.')
    return registry, evidence


def image_candidates(root, registry):
    '''Check the six local weights before starting the image experiments.'''

    selected = registry[registry.method.isin(IMAGE_METHODS)].copy()
    missing = []
    for row in selected.itertuples():
        path = Path(root) / row.checkpoint_path
        if not path.is_file():
            missing.append(row.checkpoint_path)
        elif file_sha256(path) != row.checkpoint_sha256:
            raise ValueError(f'Checkpoint checksum mismatch: {path}')
    if missing:
        raise FileNotFoundError(
            'Extract the original foundations and adaptation handoffs at the repository '
            'root. Missing checkpoint files:\n' + '\n'.join(missing)
        )
    return selected
