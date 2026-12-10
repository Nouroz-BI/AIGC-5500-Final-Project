'''
Cached pretrained-adaptation study using the frozen notebook-00 handoff.

Each fit uses train and validation only; holdout exports occur after validation
selects every learning rate. Foundations code is imported, never modified, so the
foundations study identity and its cached checkpoints stay valid.
'''

# Import required libraries
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
import torch
from torch import nn

from src.adaptation_models import (
    CONDITIONS, build_adapted_model, check_condition, frozen_state,
    merge_low_rank_adapters, parameter_groups, parameter_summary,
)
from src.artifacts import (
    artifact_hashes, finish_record, serialized_state_mb, state_sha256,
    verify_record, write_json, write_table,
)
from src.config import CLASS_NAMES, TRAINING_SEEDS
from src.experiment_data import configure_seed, make_loaders
from src.foundations import _check_inputs, _environment, _git_identity, _input_file_state
from src.foundations_reporting import mean_sd_table, slice_results
from src.preparation import file_sha256, object_sha256
from src.training import learning_rate_factor, predict_classifier, synchronize


def default_protocol():
    '''Return the adaptation protocol frozen before any trial; it mirrors foundations.'''

    return {
        'version': 'adaptation_v1', 'purpose': 'official_adaptation',
        'conditions': list(CONDITIONS), 'architecture': 'resnet18',
        'pretrained_checkpoint': 'torchvision.ResNet18_Weights.IMAGENET1K_V1',
        'epochs': 10, 'batch_size': 64, 'learning_rates': [0.001, 0.0003],
        'weight_decay': 0.01, 'gradient_clip': 1.0, 'training_seeds': [0, 1, 2],
        'tuning_seed': 0, 'optimizer': 'AdamW', 'loss': 'cross_entropy',
        'augmentation': 'none', 'class_weighting': 'none', 'num_workers': 0,
        'schedule': 'first_epoch_warmup_then_cosine',
        'selection': 'macro_f1_then_lower_loss_then_earlier_epoch_then_lower_lr',
        'input': 'team_normalization_converted_to_imagenet_inside_model_no_resize',
        'lora_rank': 8, 'lora_alpha': 16, 'lora_targets': 'all_3x3_convs_in_layer1_to_layer4',
        'depth_decay': 0.5,
        'depth_multipliers': 'head_1_layer4_decay_down_to_stem_decay_pow_5',
        'frozen_backbone_batchnorm': 'eval_mode_for_head_only_and_low_rank_adapters',
        'random_init_learning_rate': 'uniform_single_group',
    }


def validate_protocol(protocol):
    '''Prevent a shortened correctness fixture from being labeled an official run.'''

    if protocol.get('purpose') == 'official_adaptation':
        if protocol != default_protocol():
            raise ValueError('Official adaptation settings differ from the frozen protocol.')
    elif protocol.get('purpose') != 'constructed_smoke_only':
        raise ValueError('Declare official_adaptation or constructed_smoke_only explicitly.')
    if (
        protocol['epochs'] < 1 or protocol['batch_size'] < 1
        or protocol['training_seeds'] != list(TRAINING_SEEDS)
        or protocol['tuning_seed'] != 0 or len(protocol['learning_rates']) != 2
        or any(value <= 0 for value in protocol['learning_rates'])
        or protocol['conditions'] != list(CONDITIONS)
    ):
        raise ValueError('Invalid epochs, batches, seeds, conditions or learning-rate search.')


@dataclass
class AdaptationStudy:
    project_root: Path
    prepared: object
    datasets: dict
    protocol: dict
    device: object
    pretrained_state: dict
    context: dict
    folder: Path
    input_file_state: dict


@dataclass
class AdaptationRun:
    folder: Path
    record: dict
    reused: bool


def create_study(project_root, prepared, datasets, device, pretrained_state, protocol = None):
    '''Bind a study to image bytes, frozen metadata, pretrained weights, code and hardware.'''

    root, device = Path(project_root).resolve(), torch.device(device)
    protocol = default_protocol() if protocol is None else dict(protocol)
    validate_protocol(protocol)
    if set(prepared.splits) != {'train', 'holdout', 'val'}:
        raise ValueError('Adaptation must not receive a test split.')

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
    raw_inputs_sha256 = object_sha256(inputs)

    # Cross-check against the foundations reference so both studies use identical bytes
    manifest = prepared.metadata['manifest_file_sha256']
    reference_path = root / 'results' / 'foundations' / f'input_identity_{manifest[:16]}.json'
    if reference_path.exists():
        reference = json.loads(reference_path.read_text(encoding = 'utf-8'))
        if reference['raw_inputs_sha256'] != raw_inputs_sha256:
            raise ValueError('Development image bytes differ from the foundations study.')

    names = (
        'config.py', 'data.py', 'evaluation.py', 'prepared_data.py', 'experiment_data.py',
        'image_data.py', 'training.py', 'artifacts.py', 'foundations.py',
        'foundations_reporting.py', 'adaptation_models.py', 'adaptation.py', 'utils.py',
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
        'raw_inputs_sha256': raw_inputs_sha256, 'source_sha256': source,
        'pretrained_state_sha256': state_sha256(pretrained_state),
        'environment': _environment(device),
    }
    signature = object_sha256(signature_data)
    folder = root / 'results' / 'adaptation' / f'study_{signature[:16]}'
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
    return AdaptationStudy(root, prepared, datasets, protocol, device, pretrained_state,
                           context, folder, input_state)


def model_for(study, condition):
    '''Build one condition with its declared adapter rank; seed before calling.'''

    pretrained = study.pretrained_state if condition != 'random_init_control' else None
    model = build_adapted_model(
        condition, study.prepared.metadata['normalization'], pretrained,
        study.protocol['lora_rank'], study.protocol['lora_alpha'],
    )
    check_condition(model)
    return model


def condition_specifications(study):
    '''Measure parameter counts and state sizes before any training.'''

    rows = []
    for condition in CONDITIONS:
        configure_seed(0)
        model = model_for(study, condition)
        merged = merge_low_rank_adapters(model) if condition == 'low_rank_adapters' else model
        rows.append(dict(
            condition = condition, **parameter_summary(model),
            serialized_state_mb = serialized_state_mb(model.state_dict()),
            deployable_state_mb = serialized_state_mb(merged.state_dict()),
        ))
    return pd.DataFrame(rows)


def run_sanity_checks(study, steps = 200):
    '''
    Check each condition on one train image per material before full trials.

    Verifies finite nine-logit outputs, gradient flow into the intended parameters
    only, unchanged frozen tensors, and memorization of the nine images. Uses no
    validation or holdout data and is outside the comparison budget.
    '''

    _check_inputs(study)
    train = study.datasets['train']
    representatives = {}
    for index, row in enumerate(train.records):
        representatives.setdefault(int(row['label']), index)
    if set(representatives) != set(range(len(CLASS_NAMES))):
        raise ValueError('Sanity check requires every material in retained train.')
    samples = [train[representatives[label]] for label in sorted(representatives)]
    images = torch.stack([item[0] for item in samples]).to(study.device)
    labels = torch.tensor([item[1] for item in samples], dtype = torch.long,
                          device = study.device)

    rows = []
    for condition in CONDITIONS:
        configure_seed(0)
        model = model_for(study, condition).to(study.device)
        groups = parameter_groups(model, study.protocol['depth_decay'])
        optimizer = torch.optim.AdamW(
            [{'params': g['params'], 'lr': 0.003 * g['lr_multiplier']} for g in groups],
            weight_decay = 0.0,
        )
        trainable_before = state_sha256({
            n: p for n, p in model.named_parameters() if p.requires_grad
        })
        frozen_before = state_sha256(frozen_state(model))
        history = []
        for step in range(steps):
            model.train()
            optimizer.zero_grad(set_to_none = True)
            logits = model(images)
            if logits.shape != (len(labels), len(CLASS_NAMES)) or not torch.isfinite(logits).all():
                raise ValueError('Invalid sanity-check logits.')
            loss = nn.functional.cross_entropy(logits, labels)
            loss.backward()
            missing = [
                n for n, p in model.named_parameters()
                if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
            ]
            leaked = [
                n for n, p in model.named_parameters() if not p.requires_grad and p.grad is not None
            ]
            if missing or leaked:
                raise ValueError(f'{condition}: missing/nonfinite or leaked gradients.')
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite = True,
            )
            optimizer.step()
            history.append({'condition': condition, 'step': step + 1,
                            'train_loss': float(loss.item())})
        model.eval()
        with torch.inference_mode():
            logits = model(images)
            final_loss = float(nn.functional.cross_entropy(logits, labels).item())
            accuracy = float(logits.argmax(dim = 1).eq(labels).float().mean().item())
        trainable_after = state_sha256({n: p for n, p in model.named_parameters() if p.requires_grad})
        frozen_unchanged = state_sha256(frozen_state(model)) == frozen_before
        updated = trainable_after != trainable_before
        rows.append({
            'condition': condition, 'images': len(samples), 'steps': steps,
            'final_loss': final_loss, 'training_batch_accuracy': accuracy,
            'trainable_updated': updated, 'frozen_unchanged': frozen_unchanged,
            'passed': updated and frozen_unchanged and accuracy == 1.0 and final_loss <= 0.15,
            'scope': 'diagnostic_train_only_not_a_comparison_run',
        })
        write_table(history, f'sanity_{condition}_history', study.folder)
    table = pd.DataFrame(rows)
    _check_inputs(study)
    write_table(table, 'sanity_summary', study.folder)
    if not table['passed'].all():
        raise ValueError('Sanity check failed; inspect saved sanity histories before trials.')
    return table


def train_adaptation(model, train_loader, val_loader, val_frame, device, config, depth_decay):
    '''Train all declared epochs with per-group rates; select macro F1, lower loss, earlier epoch.'''

    groups = parameter_groups(model, depth_decay)
    optimizer = torch.optim.AdamW(
        [{'params': g['params'], 'lr': config['learning_rate'] * g['lr_multiplier']}
         for g in groups], weight_decay = config['weight_decay'],
    )
    trainable = [p for g in groups for p in g['params']]
    frozen_before = state_sha256(frozen_state(model))
    initial_sha = state_sha256(model.state_dict())
    history, orders, best_state, best_metrics, best_key = [], [], None, None, None
    step = 0
    synchronize(device)
    started = time.perf_counter()

    for epoch in range(config['epochs']):
        model.train()
        loss_sum, correct, examples = 0.0, 0, 0
        epoch_ids = []

        for images, labels, image_ids in train_loader:
            factor = learning_rate_factor(
                step, len(train_loader), config['epochs'], warmup = config['warmup'],
            )
            for group, spec in zip(optimizer.param_groups, groups):
                group['lr'] = config['learning_rate'] * spec['lr_multiplier'] * factor

            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none = True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss.')
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(
                trainable, max_norm = config['gradient_clip'], error_if_nonfinite = True,
            )
            if not torch.isfinite(gradient_norm):
                raise ValueError('Nonfinite training gradients.')
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            correct += int(logits.argmax(dim = 1).eq(labels).sum().item())
            examples += len(labels)
            epoch_ids.extend(image_ids)
            step += 1

        _, report = predict_classifier(
            model, val_loader, device, val_frame, config['method'], config['seed'],
        )
        textile = next(row for row in report['audit_rows']
                       if row['slice'] == 'all' and row['class_name'] == 'Textile Trash')
        row = {
            'epoch': epoch + 1, 'train_loss': loss_sum / examples,
            'train_accuracy': correct / examples, 'val_loss': report['loss'],
            'val_accuracy': report['accuracy'], 'val_macro_f1': report['macro_f1'],
            'textile_recall': textile['recall'], 'textile_tp': textile['tp'],
            'textile_support': textile['support'],
            'last_learning_rate_by_group': {
                spec['name']: group['lr'] for group, spec in zip(optimizer.param_groups, groups)
            },
        }
        history.append(row)
        orders.append(object_sha256(epoch_ids))
        key = (row['val_macro_f1'], -row['val_loss'], -row['epoch'])
        if best_key is None or key > best_key:
            best_key, best_metrics = key, dict(row)
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
        print(
            f'{config["method"]} seed {config["seed"]} lr {config["learning_rate"]}: '
            f'{epoch + 1}/{config["epochs"]} | val F1 {row["val_macro_f1"]:.4f} | '
            f'textile recall {row["textile_recall"]:.4f}', flush = True,
        )

    synchronize(device)
    elapsed = time.perf_counter() - started
    frozen_unchanged = state_sha256(frozen_state(model)) == frozen_before
    if not frozen_unchanged:
        raise ValueError('Frozen parameters or BatchNorm statistics changed during training.')
    model.load_state_dict(best_state)
    return {
        'history': history, 'best': best_metrics, 'state_dict': best_state,
        'initial_state_sha256': initial_sha, 'epoch_order_sha256': orders,
        'training_loop_seconds': elapsed, 'frozen_unchanged': frozen_unchanged,
    }


def _configuration(study, condition, seed, learning_rate):
    if condition not in CONDITIONS or seed not in TRAINING_SEEDS:
        raise ValueError('Unknown adaptation condition or experiment seed.')
    if learning_rate not in study.protocol['learning_rates']:
        raise ValueError('Learning rate is outside the frozen two-trial search.')
    protocol = study.protocol
    return {
        'method': condition, 'architecture': protocol['architecture'], 'seed': int(seed),
        'learning_rate': float(learning_rate), 'epochs': protocol['epochs'],
        'batch_size': protocol['batch_size'], 'weight_decay': protocol['weight_decay'],
        'gradient_clip': protocol['gradient_clip'], 'warmup': True,
        'lora_rank': protocol['lora_rank'], 'lora_alpha': protocol['lora_alpha'],
        'depth_decay': protocol['depth_decay'],
        'pretrained': condition != 'random_init_control',
    }


def run_adaptation_model(study, condition, seed, learning_rate):
    '''Fit a new immutable run or verify every artifact before reusing its saved result.'''

    _check_inputs(study)
    config = _configuration(study, condition, seed, learning_rate)
    signature = object_sha256({'study': study.context['signature'], 'config': config})
    folder = study.folder / 'runs' / signature[:16]
    checkpoint = study.project_root / 'checkpoints' / 'adaptation' / signature[:16] / 'best.pt'
    result_path = folder / 'run.json'
    if result_path.exists():
        record = verify_record(result_path, study.project_root, signature)
        print(f'Reusing verified {condition}, seed {seed}, lr {learning_rate}.', flush = True)
        return AdaptationRun(folder, record, True)
    if folder.exists():
        raise ValueError(f'Incomplete run exists at {folder}; inspect it before any new fit.')
    if checkpoint.exists():
        raise ValueError(f'Unregistered checkpoint already exists: {checkpoint}')

    folder.mkdir(parents = True)
    write_json(folder / 'started.json', {'signature': signature, 'config': config}, True)
    started = time.perf_counter()
    configure_seed(seed)
    loaders = make_loaders(study.datasets, seed = seed, batch_size = config['batch_size'])
    model = model_for(study, condition).to(study.device)
    summary = parameter_summary(model)
    trained = train_adaptation(
        model, loaders['train'], loaders['val'], study.prepared.split('val'),
        study.device, config, config['depth_decay'],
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
        model, loaders['val'], study.device, study.prepared.split('val'), condition, seed,
    )
    merged = merge_low_rank_adapters(model) if condition == 'low_rank_adapters' else model
    paths = [checkpoint]
    paths += write_table(trained['history'], 'history', folder)
    paths += write_table(predictions, 'val_predictions', folder)
    paths += write_table(report['audit_rows'], 'val_audits', folder)
    paths.append(write_json(folder / 'val_metrics.json', report, immutable = True))
    record = {
        'signature': signature, 'study_signature': study.context['signature'],
        'config': config, 'best': trained['best'], 'val_report': report,
        'initial_state_sha256': trained['initial_state_sha256'],
        'epoch_order_sha256': trained['epoch_order_sha256'],
        'frozen_state_unchanged': trained['frozen_unchanged'],
        'training_loop_seconds': trained['training_loop_seconds'],
        'run_wall_seconds': time.perf_counter() - started,
        'parameters': summary['total_parameters'],
        'trainable_parameters': summary['trainable_parameters'],
        'adapter_parameters': summary['adapter_parameters'],
        'serialized_state_mb': serialized_state_mb(trained['state_dict']),
        'deployable_state_mb': serialized_state_mb(merged.state_dict()),
        'checkpoint_path': checkpoint.relative_to(study.project_root).as_posix(),
        'checkpoint_sha256': file_sha256(checkpoint),
        'artifact_sha256': artifact_hashes(paths, study.project_root),
    }
    record = finish_record(result_path, record)
    return AdaptationRun(folder, record, False)


def tuning_table(trials):
    '''Describe every validation-selected seed-0 trial, including unsuccessful settings.'''

    return pd.DataFrame([
        dict(run.record['config'], **{
            'best_epoch': run.record['best']['epoch'],
            'val_macro_f1': run.record['val_report']['macro_f1'],
            'val_loss': run.record['val_report']['loss'],
            'trainable_parameters': run.record['trainable_parameters'],
            'training_loop_seconds': run.record['training_loop_seconds'],
            'run_id': run.record['signature'][:16], 'cache_reused': run.reused,
        }) for run in trials
    ])


def run_tuning(study):
    '''Use the identical two-learning-rate, seed-0 budget for every condition.'''

    return [
        run_adaptation_model(study, condition, 0, learning_rate)
        for condition in CONDITIONS
        for learning_rate in study.protocol['learning_rates']
    ]


def select_configurations(trials):
    '''Select solely from validation; preserve the declared deterministic tie-breaks.'''

    selected = {}
    for condition in CONDITIONS:
        candidates = [run for run in trials if run.record['config']['method'] == condition]
        if len(candidates) != 2:
            raise ValueError('Selection requires both declared learning-rate trials per condition.')
        selected[condition] = max(candidates, key = lambda run: (
            run.record['val_report']['macro_f1'], -run.record['val_report']['loss'],
            -run.record['best']['epoch'], -run.record['config']['learning_rate'],
        ))
    return selected


def run_comparisons(study, selected):
    '''Reuse matching seed-0 trials, then fit seeds 1 and 2 at each selected learning rate.'''

    if any(run.record['study_signature'] != study.context['signature']
           for run in selected.values()):
        raise ValueError('Selected trials belong to a different study.')
    return [
        run_adaptation_model(
            study, condition, seed, selected[condition].record['config']['learning_rate'],
        )
        for condition in CONDITIONS
        for seed in study.protocol['training_seeds']
    ]


def load_run_model(study, run):
    '''Load a verified selected checkpoint without calling any fitting function.'''

    record = verify_record(run.folder / 'run.json', study.project_root, run.record['signature'])
    saved = torch.load(study.project_root / record['checkpoint_path'],
                       map_location = 'cpu', weights_only = True)
    if saved['run_signature'] != record['signature']:
        raise ValueError('Checkpoint belongs to a different run.')
    model = build_adapted_model(
        record['config']['method'], study.prepared.metadata['normalization'], None,
        record['config']['lora_rank'], record['config']['lora_alpha'], for_loading = True,
    )
    model.load_state_dict(saved['state_dict'], strict = True)
    return model.to(study.device)


def load_adaptation_checkpoint(path, expected_sha256, device = 'cpu', merge = False):
    '''
    Load a teammate's registered adaptation model without a Study object or download.

    Set merge = True to fold low-rank adapters into plain convolutions for CPU
    benchmarking or quantization; the merged model needs no adapter code.
    '''

    if file_sha256(path) != expected_sha256:
        raise ValueError('Transferred checkpoint checksum differs from the registry.')
    payload = torch.load(path, map_location = 'cpu', weights_only = True)
    identity, config = payload['data_identity'], payload['config']
    if identity['class_names'] != list(CLASS_NAMES):
        raise ValueError('Checkpoint class mapping differs from the team mapping.')
    model = build_adapted_model(
        config['method'], identity['normalization'], None,
        config['lora_rank'], config['lora_alpha'], for_loading = True,
    )
    model.load_state_dict(payload['state_dict'], strict = True)
    if merge and config['method'] == 'low_rank_adapters':
        model = merge_low_rank_adapters(model)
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


def validate_final_runs(runs):
    '''Require exactly three seeds for all four conditions from one study.'''

    lookup = {(run.record['config']['method'], run.record['config']['seed']): run for run in runs}
    expected = {(condition, seed) for condition in CONDITIONS for seed in TRAINING_SEEDS}
    if len(runs) != len(lookup) or set(lookup) != expected:
        raise ValueError('Final evidence requires exactly three seeds for all four conditions.')
    if len({run.record['study_signature'] for run in runs}) != 1:
        raise ValueError('Final comparison runs come from different studies.')
    if not all(run.record['frozen_state_unchanged'] for run in runs):
        raise ValueError('A run changed parameters that should have stayed frozen.')
    return lookup


def per_seed_results(runs):
    '''Keep every seed's textile numerator, denominator, Wilson interval and cost visible.'''

    rows = []
    for run in runs:
        record, config = run.record, run.record['config']
        report = record['val_report']
        textile = next(row for row in report['audit_rows']
                       if row['slice'] == 'all' and row['class_name'] == 'Textile Trash')
        low_textile = next(row for row in report['audit_rows']
                           if row['slice'] == 'low_contrast'
                           and row['class_name'] == 'Textile Trash')
        rows.append({
            'method': config['method'], 'seed': config['seed'], 'split': 'val',
            'run_id': record['signature'][:16], 'learning_rate': config['learning_rate'],
            'best_epoch': record['best']['epoch'], 'n': report['n'],
            'accuracy': report['accuracy'], 'macro_f1': report['macro_f1'],
            'val_loss': report['loss'], 'textile_tp': textile['tp'],
            'textile_support': textile['support'], 'textile_recall': textile['recall'],
            'textile_ci95_low': textile['recall_ci95_low'],
            'textile_ci95_high': textile['recall_ci95_high'],
            'textile_fpr': textile['false_positive_rate'],
            'textile_negative_support': textile['negative_support'],
            'low_contrast_textile_recall': low_textile['recall'],
            'low_contrast_textile_support': low_textile['support'],
            'training_loop_seconds': record['training_loop_seconds'],
            'parameters': record['parameters'],
            'trainable_parameters': record['trainable_parameters'],
            'adapter_parameters': record['adapter_parameters'],
            'serialized_state_mb': record['serialized_state_mb'],
            'deployable_state_mb': record['deployable_state_mb'],
            'seed0_tuning_reused': config['seed'] == 0,
        })
    order = {name: index for index, name in enumerate(CONDITIONS)}
    frame = pd.DataFrame(rows)
    return frame.sort_values(
        ['method', 'seed'], key = lambda column: column.map(order) if column.name == 'method' else column,
    ).reset_index(drop = True)


def paired_against_random(per_seed):
    '''Seed-matched differences from the control; matched loader order, not matched weights.'''

    table = per_seed.set_index(['method', 'seed'])
    rows = []
    for condition in CONDITIONS[:3]:
        for seed in TRAINING_SEEDS:
            adapted, control = table.loc[(condition, seed)], table.loc[('random_init_control', seed)]
            rows.append({
                'comparison': f'{condition}_minus_random_init', 'seed': seed,
                'delta_macro_f1': adapted['macro_f1'] - control['macro_f1'],
                'delta_textile_recall': adapted['textile_recall'] - control['textile_recall'],
                'delta_textile_fpr': adapted['textile_fpr'] - control['textile_fpr'],
                'delta_training_seconds': adapted['training_loop_seconds']
                - control['training_loop_seconds'],
            })
    return pd.DataFrame(rows)


def foundations_reference(project_root):
    '''Load saved scratch-CNN seed results from Daniel's study when exactly one exists.'''

    studies = sorted((Path(project_root) / 'results' / 'foundations').glob('study_*'))
    paths = [study / 'per_seed_metrics.csv' for study in studies
             if (study / 'per_seed_metrics.csv').exists()]
    if len(paths) != 1:
        return None
    frame = pd.read_csv(paths[0])
    return frame.loc[frame['method'].eq('scratch_cnn')].reset_index(drop = True)


def export_adaptation_results(study, runs, selected):
    '''Export final validation evidence and holdout predictions for downstream owners.'''

    validate_final_runs(runs)
    per_seed = per_seed_results(runs)
    summary = mean_sd_table(per_seed, ['method'], [
        'accuracy', 'macro_f1', 'textile_recall', 'textile_fpr', 'val_loss',
        'training_loop_seconds', 'trainable_parameters', 'deployable_state_mb',
    ])
    audits = slice_results(runs)
    groups = mean_sd_table(audits, ['method', 'slice', 'class_name'],
                           ['recall', 'false_positive_rate'])
    pairs = paired_against_random(per_seed)
    pair_summary = mean_sd_table(pairs, ['comparison'], [
        'delta_macro_f1', 'delta_textile_recall', 'delta_textile_fpr', 'delta_training_seconds',
    ])
    selections = pd.DataFrame([
        {'method': method, 'learning_rate': run.record['config']['learning_rate'],
         'selected_trial': run.record['signature'][:16],
         'selected_epoch': run.record['best']['epoch'], 'selection_uses': 'validation_only'}
        for method, run in selected.items()
    ])

    registry, confusion = [], []
    for run in runs:
        heldout = export_holdout(study, run)
        record, config = run.record, run.record['config']
        frame = pd.read_csv(run.folder / 'val_predictions.csv')
        for truth in range(len(CLASS_NAMES)):
            support = int(frame['y_true'].eq(truth).sum())
            for prediction in range(len(CLASS_NAMES)):
                count = int((frame['y_true'].eq(truth) & frame['y_pred'].eq(prediction)).sum())
                confusion.append({
                    'method': config['method'], 'seed': config['seed'],
                    'true_class': CLASS_NAMES[truth], 'predicted_class': CLASS_NAMES[prediction],
                    'count': count, 'true_support': support,
                    'fraction_of_true_class': count / support if support else None,
                })
        relative = lambda path: path.relative_to(study.project_root).as_posix()
        registry.append({
            'method': config['method'], 'architecture': config['architecture'],
            'seed': config['seed'], 'run_signature': record['signature'],
            'checkpoint_path': record['checkpoint_path'],
            'checkpoint_sha256': record['checkpoint_sha256'],
            'manifest_file_sha256': study.prepared.metadata['manifest_file_sha256'],
            'config_sha256': object_sha256(config),
            'serialized_state_mb': record['serialized_state_mb'],
            'deployable_state_mb': record['deployable_state_mb'],
            'run_record': relative(run.folder / 'run.json'),
            'val_predictions': relative(run.folder / 'val_predictions.csv'),
            'holdout_predictions': relative(run.folder / 'holdout_predictions.csv'),
            'holdout_export_signature': heldout['signature'],
        })

    tables = {
        'per_seed_metrics': per_seed, 'metric_summary': summary,
        'per_seed_slice_audits': audits, 'slice_summary': groups,
        'paired_vs_random_init': pairs, 'paired_vs_random_init_summary': pair_summary,
        'selected_configurations': selections, 'checkpoint_registry': pd.DataFrame(registry),
        'confusion_counts': pd.DataFrame(confusion),
    }
    for name, frame in tables.items():
        write_table(frame, name, study.folder)
    write_json(study.folder / 'completion.json', {
        'study_signature': study.context['signature'],
        'status': 'adaptation_validation_complete_test_not_evaluated',
        'purpose': study.protocol['purpose'], 'final_runs': len(runs),
        'validation_images_per_seed': len(study.prepared.split('val')),
        'holdout_images_per_seed': len(study.prepared.split('holdout')),
        'test_predictions': False,
        'report_source_sha256': file_sha256(Path(__file__)),
        'uncertainty': 'Wilson intervals per seed; sample SD across three seeds; no pooled n',
    })
    return tables


def make_checkpoint_bundle(study, runs):
    '''Create an ignored ZIP with registered checkpoints and evidence for teammates.'''

    paths = {study.folder / 'study.json', study.folder / 'checkpoint_registry.json',
             study.folder / 'checkpoint_registry.csv'}
    for run in runs:
        paths.add(run.folder / 'run.json')
        paths.add(run.folder / 'holdout_export.json')
        verified = verify_record(run.folder / 'run.json', study.project_root,
                                 run.record['signature'])
        heldout = export_holdout(study, run)
        for record in (verified, heldout):
            paths.update(study.project_root / name for name in record['artifact_sha256'])
    destination = study.project_root / 'checkpoints' / 'adaptation' / (
        f'handoff_{study.context["signature"][:16]}.zip'
    )
    temporary = destination.with_suffix('.tmp')
    with ZipFile(temporary, 'w', compression = ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, path.relative_to(study.project_root).as_posix())
    temporary.replace(destination)
    return destination


def interpretation_markdown(study, tables, reference = None):
    '''Describe measured validation evidence without inventing a deployment verdict.'''

    per_seed, summary = tables['per_seed_metrics'], tables['metric_summary']
    f1 = summary.loc[summary['metric'].eq('macro_f1')].sort_values('mean', ascending = False)
    best = f1.iloc[0]
    lines = [
        f'**Run purpose:** `{study.protocol["purpose"]}`. Values come from this study\'s '
        'saved predictions and histories.', '',
        f'**Highest mean validation macro F1:** `{best["method"]}` ({best["mean"]:.4f}; '
        f'sample SD {best["sample_sd"]:.4f}). This ranks the four adaptation conditions only.', '',
    ]
    if reference is not None and len(reference):
        lines += [
            f'**Foundations scratch CNN (Daniel):** mean validation macro F1 '
            f'{reference["macro_f1"].mean():.4f}; mean textile recall '
            f'{reference["textile_recall"].mean():.4f}. Same frozen images and seeds.', '',
        ]
    lines.append('**Textile recall against the fixed 70% requirement:**\n')
    for method, part in per_seed.groupby('method', sort = False):
        passed = int(part['textile_recall'].ge(0.70).sum())
        lines.append(
            f'- `{method}`: {passed}/3 seeds meet the point-recall requirement; range '
            f'{part["textile_recall"].min():.3f} to {part["textile_recall"].max():.3f}.'
        )
    lines += ['', '**Deployable state size against the 50 MB budget (one model, before the '
              'cheap CNN, router or compression):**\n']
    for method, part in per_seed.groupby('method', sort = False):
        lines.append(f'- `{method}`: {part["deployable_state_mb"].iloc[0]:.3f} MB decimal.')
    lines += [
        '', '**Scope:** weights were fitted on train, learning rate and epoch selection used '
        'validation, and holdout predictions were exported after selection. Test was not '
        'evaluated. Training times are GPU measurements and do not establish CPU latency; '
        'the common benchmark belongs to compression and cost. The three seeds reuse the '
        'same validation images and are not independent samples.',
    ]
    return '\n'.join(lines)
