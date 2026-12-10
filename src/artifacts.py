'''Hash, write and verify portable experiment artifacts without hidden retraining.'''

# Import required libraries
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Reuse the project's canonical JSON and file hashing definitions
from src.preparation import file_sha256, object_sha256
from src.utils import save_table


def plain_values(value):
    '''Convert table scalars to JSON primitives; undefined report values become null.'''

    if isinstance(value, dict):
        return {str(key): plain_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_values(item) for item in value]
    if isinstance(value, np.generic):
        return plain_values(value.item())
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value, immutable = False):
    '''Write valid JSON atomically; optionally refuse a different existing artifact.'''

    path = Path(path)
    data = (json.dumps(plain_values(value), indent = 2, allow_nan = False) + '\n').encode()
    path.parent.mkdir(parents = True, exist_ok = True)

    if path.exists():
        if path.read_bytes() == data:
            return path
        if immutable:
            raise ValueError(f'A different immutable artifact already exists: {path}')

    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)
    return path


def write_table(rows, name, folder):
    '''Export the same finite/null records as CSV and JSON using the shared helper.'''

    records = rows.to_dict(orient = 'records') if isinstance(rows, pd.DataFrame) else rows
    records = plain_values(records)
    save_table(records, name = name, folder = str(folder))
    return [Path(folder) / f'{name}.csv', Path(folder) / f'{name}.json']


def state_sha256(state):
    '''Hash tensor values, shapes and dtypes independently of checkpoint ZIP details.'''

    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def serialized_state_mb(state):
    '''Measure decimal MB of serialized weights/buffers, separately from metadata.'''

    stream = io.BytesIO()
    torch.save(state, stream)
    return len(stream.getvalue()) / 1e6


def artifact_hashes(paths, project_root):
    '''Store relative paths so checked artifacts can move between team machines.'''

    root = Path(project_root).resolve()
    return {
        Path(path).resolve().relative_to(root).as_posix(): file_sha256(path)
        for path in paths
    }


def verify_record(path, project_root, expected_signature):
    '''Reject incomplete, changed or missing evidence instead of training again.'''

    path, root = Path(path), Path(project_root).resolve()
    try:
        record = json.loads(path.read_text(encoding = 'utf-8'))
        payload = {key: value for key, value in record.items() if key != 'payload_sha256'}
        if (
            record.get('signature') != expected_signature
            or object_sha256(payload) != record.get('payload_sha256')
        ):
            raise ValueError('Run metadata differs from its recorded signature or checksum.')

        for relative, digest in record['artifact_sha256'].items():
            target = (root / relative).resolve()
            if (
                not target.is_relative_to(root) or not target.is_file()
                or file_sha256(target) != digest
            ):
                raise ValueError(f'Missing or changed artifact: {relative}')
    except (OSError, KeyError, json.JSONDecodeError) as error:
        raise ValueError(f'Incomplete cached evidence: {path}') from error
    return record


def finish_record(path, record):
    '''Write the completion marker last, after every referenced file has been saved.'''

    record = plain_values(record)
    record['payload_sha256'] = object_sha256(record)
    write_json(path, record, immutable = True)
    return record
