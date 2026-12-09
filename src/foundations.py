'''
Complete, cached foundations study using the frozen notebook-00 handoff.

The public functions also support the final master notebook. Each fit uses train
and validation only; holdout exports occur after configuration selection.
'''

# Import required libraries
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pandas as pd
from PIL import __version__ as pillow_version
import torch

from src.artifacts import (
    artifact_hashes, finish_record, serialized_state_mb,
    verify_record, write_json, write_table,
)
from src.config import CLASS_NAMES, TRAINING_SEEDS
from src.experiment_data import configure_seed, make_loaders
from src.foundations_models import build_foundations_model
from src.preparation import file_sha256, object_sha256
from src.training import predict_classifier, tiny_batch_check, train_classifier


METHODS = {
    'baseline_mlp': 'pooled_mlp',
    'scratch_cnn': 'scratch_cnn',
    'scratch_cnn_no_warmup': 'scratch_cnn',
}


def default_protocol():
    '''Return a fresh copy of the classifier protocol frozen before comparisons.'''

    return {
        'version': 'foundations_v1', 'purpose': 'official_foundations',
        'epochs': 10, 'batch_size': 64, 'learning_rates': [0.001, 0.0003],
        'weight_decay': 0.01, 'gradient_clip': 1.0, 'training_seeds': [0, 1, 2],
        'tuning_seed': 0, 'optimizer': 'AdamW', 'loss': 'cross_entropy',
        'augmentation': 'none', 'class_weighting': 'none', 'num_workers': 0,
        'selection': 'macro_f1_then_lower_loss_then_earlier_epoch_then_lower_lr',
        'schedule': 'first_epoch_warmup_then_cosine',
        'ablation': 'constant_base_lr_in_epoch_1_then_identical_cosine',
    }


def validate_protocol(protocol):
    '''Prevent a shortened correctness fixture from being labeled an official run.'''

    if protocol.get('purpose') == 'official_foundations':
        if protocol != default_protocol():
            raise ValueError('Official foundations settings differ from the frozen protocol.')
    elif protocol.get('purpose') != 'constructed_smoke_only':
        raise ValueError('Declare official_foundations or constructed_smoke_only explicitly.')
    if (
        protocol['epochs'] < 1 or protocol['batch_size'] < 1
        or protocol['training_seeds'] != list(TRAINING_SEEDS)
        or protocol['tuning_seed'] != 0 or len(protocol['learning_rates']) != 2
        or any(value <= 0 for value in protocol['learning_rates'])
    ):
        raise ValueError('Invalid epochs, batches, seeds or learning-rate search.')


def _git_identity(root):
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd = root, text = True,
            stderr = subprocess.DEVNULL,
        ).strip()
        dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], cwd = root, text = True,
            stderr = subprocess.DEVNULL,
        ).strip())
        return {'commit': commit, 'dirty': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': 'unavailable', 'dirty': None}


def _environment(device):
    hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor()
    try:
        torchvision = importlib.metadata.version('torchvision')
    except importlib.metadata.PackageNotFoundError:
        torchvision = None
    driver = None
    if device.type == 'cuda':
        try:
            driver = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                text = True, stderr = subprocess.DEVNULL, timeout = 10,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            driver = 'unavailable'
    return {
        'device': str(device), 'hardware': hardware, 'platform': platform.platform(),
        'python': platform.python_version(), 'torch': str(torch.__version__),
        'torchvision': torchvision, 'numpy': np.__version__, 'pandas': pd.__version__,
        'pillow': pillow_version, 'cuda_runtime': torch.version.cuda, 'driver': driver,
        'cudnn': torch.backends.cudnn.version(), 'cpu_threads': torch.get_num_threads(),
    }


@dataclass
class FoundationsStudy:
    project_root: Path
    prepared: object
    datasets: dict
    protocol: dict
    device: object
    context: dict
    folder: Path
    input_file_state: dict


@dataclass
class FoundationRun:
    folder: Path
    record: dict
    reused: bool


def _input_file_state(datasets):
    state = {}
    for dataset in datasets.values():
        for row in dataset.records:
            info = (dataset.image_root / row['image_id']).stat()
            state[row['image_id']] = [info.st_size, info.st_mtime_ns]
    return state


def _check_inputs(study):
    try:
        unchanged = _input_file_state(study.datasets) == study.input_file_state
    except OSError as error:
        raise ValueError('Raw inputs changed during this study execution.') from error
    if not unchanged:
        raise ValueError('Raw inputs changed during this study execution.')


def create_study(project_root, prepared, datasets, device, protocol = None):
    '''Bind a study to actual image bytes, frozen metadata, source code and hardware.'''

    root, device = Path(project_root).resolve(), torch.device(device)
    protocol = default_protocol() if protocol is None else dict(protocol)
    validate_protocol(protocol)
    if set(prepared.splits) != {'train', 'holdout', 'val'}:
        raise ValueError('Foundations must not receive a test split.')

    input_state = _input_file_state(datasets)
    inputs = []
    for split in ('train', 'holdout', 'val'):
        frame = prepared.split(split)
        if object_sha256(datasets[split].records) != object_sha256(frame.to_dict('records')):
            raise ValueError('A Dataset differs from its frozen manifest records.')
        for row in frame.to_dict('records'):
            inputs.append({
                'split': split, 'image_id': row['image_id'],
                'file_sha256': file_sha256(datasets[split].image_root / row['image_id']),
            })
    if _input_file_state(datasets) != input_state:
        raise ValueError('Raw inputs changed while establishing the study identity.')

    # Once established, keep the actual raw input bytes fixed across later code/runs
    reference_path = root / 'results' / 'foundations' / (
        f'input_identity_{prepared.metadata["manifest_file_sha256"][:16]}.json'
    )
    reference = {
        'manifest_file_sha256': prepared.metadata['manifest_file_sha256'],
        'raw_inputs_sha256': object_sha256(inputs),
    }
    if reference_path.exists():
        existing = json.loads(reference_path.read_text(encoding = 'utf-8'))
        if existing != reference:
            raise ValueError('Development image bytes changed; restore the frozen raw inputs.')
    else:
        write_json(reference_path, reference, immutable = True)

    # Git commit/dirty state is provenance, not a cache key: committing unchanged code
    # must not invalidate a trained checkpoint. Source bytes remain part of the key.
    names = (
        'config.py', 'data.py', 'evaluation.py', 'prepared_data.py', 'experiment_data.py',
        'image_data.py', 'models.py', 'foundations_models.py', 'training.py',
        'artifacts.py', 'foundations.py', 'utils.py',
    )
    source = {f'src/{name}': file_sha256(root / 'src' / name) for name in names}
    metadata = prepared.metadata
    identity = {
        key: metadata[key] for key in (
            'manifest_file_sha256', 'image_size', 'class_names', 'normalization',
            'split_seed', 'config_sha256', 'source',
        )
    }
    signature_data = {
        'protocol': protocol, 'data_identity': identity,
        'raw_inputs_sha256': object_sha256(inputs), 'source_sha256': source,
        'environment': _environment(device),
    }
    signature = object_sha256(signature_data)
    folder = root / 'results' / 'foundations' / f'study_{signature[:16]}'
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
        write_table(inputs, 'raw_input_hashes', folder)
    return FoundationsStudy(root, prepared, datasets, protocol, device, context, folder,
                            input_state)


def model_specifications():
    '''Measure actual model sizes; these are not official end-to-end CPU costs.'''

    rows = []
    for architecture in ('pooled_mlp', 'scratch_cnn'):
        model = build_foundations_model(architecture)
        rows.append({
            'architecture': architecture,
            'parameters': sum(parameter.numel() for parameter in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'serialized_state_mb': serialized_state_mb(model.state_dict()),
        })
    return pd.DataFrame(rows)


def run_sanity_checks(study, steps = 200):
    '''Run the train-only correctness diagnostic for each architecture before full trials.'''

    _check_inputs(study)
    rows = []
    for architecture in ('pooled_mlp', 'scratch_cnn'):
        summary, history = tiny_batch_check(
            lambda: build_foundations_model(architecture), study.datasets['train'],
            study.device, seed = 0, steps = steps,
        )
        summary['architecture'] = architecture
        write_table(history, f'sanity_{architecture}_history', study.folder)
        write_json(study.folder / f'sanity_{architecture}.json', summary)
        rows.append(summary)
    table = pd.DataFrame(rows)
    _check_inputs(study)
    write_table(table, 'sanity_summary', study.folder)
    if not table['passed'].all():
        raise ValueError('Tiny-batch overfit failed; inspect saved sanity histories before trials.')
    return table


def _configuration(study, method, seed, learning_rate):
    if method not in METHODS or seed not in TRAINING_SEEDS:
        raise ValueError('Unknown foundations method or experiment seed.')
    if learning_rate not in study.protocol['learning_rates']:
        raise ValueError('Learning rate is outside the frozen two-trial search.')
    return {
        'method': method, 'architecture': METHODS[method], 'seed': int(seed),
        'learning_rate': float(learning_rate), 'epochs': study.protocol['epochs'],
        'batch_size': study.protocol['batch_size'],
        'weight_decay': study.protocol['weight_decay'],
        'gradient_clip': study.protocol['gradient_clip'],
        'warmup': method != 'scratch_cnn_no_warmup',
    }


def run_foundations_model(study, method, seed, learning_rate):
    '''Fit a new immutable run or verify every artifact before reusing its saved result.'''

    _check_inputs(study)
    config = _configuration(study, method, seed, learning_rate)
    signature = object_sha256({'study': study.context['signature'], 'config': config})
    folder = study.folder / 'runs' / signature[:16]
    checkpoint = study.project_root / 'checkpoints' / 'foundations' / signature[:16] / 'best.pt'
    result_path = folder / 'run.json'
    if result_path.exists():
        record = verify_record(result_path, study.project_root, signature)
        print(f'Reusing verified {method}, seed {seed}, lr {learning_rate}.', flush = True)
        return FoundationRun(folder, record, True)
    if folder.exists():
        raise ValueError(f'Incomplete run exists at {folder}; inspect it before any new fit.')
    if checkpoint.exists():
        raise ValueError(f'Unregistered checkpoint already exists: {checkpoint}')

    folder.mkdir(parents = True)
    write_json(folder / 'started.json', {'signature': signature, 'config': config}, True)
    started = time.perf_counter()
    configure_seed(seed)
    loaders = make_loaders(study.datasets, seed = seed, batch_size = config['batch_size'])
    model = build_foundations_model(config['architecture']).to(study.device)
    trained = train_classifier(
        model, loaders['train'], loaders['val'], study.prepared.split('val'),
        study.device, config,
    )
    _check_inputs(study)

    checkpoint.parent.mkdir(parents = True, exist_ok = True)
    torch.save({
        'state_dict': trained['state_dict'], 'config': config,
        'data_identity': study.context['signature_data']['data_identity'],
        'study_signature': study.context['signature'], 'run_signature': signature,
        'best_epoch': trained['best']['epoch'],
    }, checkpoint)
    predictions, report = predict_classifier(
        model, loaders['val'], study.device, study.prepared.split('val'), method, seed,
    )
    paths = [checkpoint]
    paths += write_table(trained['history'], 'history', folder)
    paths += write_table(predictions, 'val_predictions', folder)
    paths += write_table(report['audit_rows'], 'val_audits', folder)
    metrics_path = write_json(folder / 'val_metrics.json', report, immutable = True)
    paths.append(metrics_path)
    record = {
        'signature': signature, 'study_signature': study.context['signature'],
        'config': config, 'best': trained['best'], 'val_report': report,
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
    record = finish_record(result_path, record)
    return FoundationRun(folder, record, False)


def tuning_table(trials):
    '''Describe every validation-selected seed-0 trial, including unsuccessful settings.'''

    return pd.DataFrame([
        dict(run.record['config'], **{
            'best_epoch': run.record['best']['epoch'],
            'val_macro_f1': run.record['val_report']['macro_f1'],
            'val_loss': run.record['val_report']['loss'],
            'training_loop_seconds': run.record['training_loop_seconds'],
            'run_id': run.record['signature'][:16], 'cache_reused': run.reused,
        }) for run in trials
    ])


def run_tuning(study):
    '''Use the identical two-learning-rate, seed-0 budget for baseline and scratch CNN.'''

    return [
        run_foundations_model(study, method, 0, learning_rate)
        for method in ('baseline_mlp', 'scratch_cnn')
        for learning_rate in study.protocol['learning_rates']
    ]


def select_configurations(trials):
    '''Select solely from validation; preserve the declared deterministic tie-breaks.'''

    selected = {}
    for method in ('baseline_mlp', 'scratch_cnn'):
        candidates = [run for run in trials if run.record['config']['method'] == method]
        if len(candidates) != 2:
            raise ValueError('Selection requires both declared learning-rate trials per model.')
        selected[method] = max(candidates, key = lambda run: (
            run.record['val_report']['macro_f1'], -run.record['val_report']['loss'],
            -run.record['best']['epoch'], -run.record['config']['learning_rate'],
        ))
    return selected


def run_comparisons(study, selected):
    '''Reuse matching seed-0 trials, then fit remaining seeds and the paired ablation.'''

    runs = []
    if any(run.record['study_signature'] != study.context['signature']
           for run in selected.values()):
        raise ValueError('Selected trials belong to a different study.')
    for method in METHODS:
        reference = 'scratch_cnn' if method == 'scratch_cnn_no_warmup' else method
        learning_rate = selected[reference].record['config']['learning_rate']
        for seed in study.protocol['training_seeds']:
            runs.append(run_foundations_model(study, method, seed, learning_rate))
    return runs


def load_run_model(study, run):
    '''Load a verified selected checkpoint without calling any fitting function.'''

    record = verify_record(run.folder / 'run.json', study.project_root, run.record['signature'])
    checkpoint = study.project_root / record['checkpoint_path']
    saved = torch.load(checkpoint, map_location = 'cpu', weights_only = True)
    if saved['run_signature'] != record['signature']:
        raise ValueError('Checkpoint belongs to a different run.')
    model = build_foundations_model(record['config']['architecture'])
    model.load_state_dict(saved['state_dict'], strict = True)
    return model.to(study.device)


def load_foundations_checkpoint(path, expected_sha256, device = 'cpu'):
    '''Load a teammate's registered model and its input identity without a Study object.'''

    if file_sha256(path) != expected_sha256:
        raise ValueError('Transferred checkpoint checksum differs from the registry.')
    payload = torch.load(path, map_location = 'cpu', weights_only = True)
    if payload['data_identity']['class_names'] != list(CLASS_NAMES):
        raise ValueError('Checkpoint class mapping differs from the team mapping.')
    model = build_foundations_model(payload['config']['architecture'])
    model.load_state_dict(payload['state_dict'], strict = True)
    return model.to(device).eval(), payload


def export_holdout(study, run):
    '''Export holdout predictions after selection; reuse only checksum-verified exports.'''

    _check_inputs(study)
    marker = run.folder / 'holdout_export.json'
    signature = object_sha256({
        'run_signature': run.record['signature'], 'split': 'holdout',
        'raw_inputs': study.context['signature_data']['raw_inputs_sha256'],
    })
    if marker.exists():
        return verify_record(marker, study.project_root, signature)
    if any((run.folder / f'{name}.{suffix}').exists()
           for name in ('holdout_predictions', 'holdout_audits') for suffix in ('csv', 'json')):
        raise ValueError('Incomplete holdout export exists; inspect before replacing evidence.')
    model = load_run_model(study, run)
    loader = make_loaders(
        study.datasets, run.record['config']['seed'], study.protocol['batch_size'],
    )['holdout']
    table, report = predict_classifier(
        model, loader, study.device, study.prepared.split('holdout'),
        run.record['config']['method'], run.record['config']['seed'],
    )
    _check_inputs(study)
    paths = write_table(table, 'holdout_predictions', run.folder)
    paths += write_table(report['audit_rows'], 'holdout_audits', run.folder)
    return finish_record(marker, {
        'signature': signature, 'report': report,
        'artifact_sha256': artifact_hashes(paths, study.project_root),
    })
