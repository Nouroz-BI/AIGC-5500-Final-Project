'''Reproduce Notebook 05 training and export without running CPU benchmarks.'''

import copy
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.adaptation import load_adaptation_checkpoint
from src.artifacts import state_sha256
from src.config import TRAINING_SEEDS
from src.experiment_data import configure_seed, make_loaders
from src.foundations import load_foundations_checkpoint
from src.preparation import file_sha256
from src.training import learning_rate_factor, predict_classifier

ORIGINAL_RUN = Path('results/compression_cost/run_c1483d986a13')
METHODS = {
    'foundations': ('baseline_mlp', 'scratch_cnn', 'scratch_cnn_no_warmup'),
    'adaptation': ('head_only', 'low_rank_adapters', 'full_depth_dependent', 'random_init_control'),
}
STUDENTS = ('labels_only_student', 'distilled_student')
QUANTIZED = ('dynamic_int8', 'static_int8_per_tensor', 'static_int8_per_channel')
ENGINE = 'onednn'


def resolve_sources(root):
    '''Recover exact checkpoints by the hashes recorded in the original study.'''
    registry = pd.read_csv(root / ORIGINAL_RUN / 'source_registry.csv')
    expected = {(m, s) for methods in METHODS.values() for m in methods for s in TRAINING_SEEDS}
    if len(registry) != 21 or set(zip(registry.method, registry.seed)) != expected:
        raise ValueError('Unexpected original source registry.')
    missing = []
    for component, methods in METHODS.items():
        hashes = {}
        for candidate in (root / 'checkpoints' / component).rglob('best.pt'):
            hashes.setdefault(file_sha256(candidate), candidate)
        for idx, row in registry[registry.method.isin(methods)].iterrows():
            path = hashes.get(row.checkpoint_sha256)
            if path is None:
                missing.append(f'{row.method}, seed {row.seed}: {row.checkpoint_sha256}')
            else:
                registry.loc[idx, 'resolved_checkpoint'] = path.relative_to(root).as_posix()
    if missing:
        raise FileNotFoundError('Missing original checkpoints:\n' + '\n'.join(missing))
    return registry


def load_source(root, registry, method, seed):
    row = registry.loc[(registry.method == method) & (registry.seed == seed)].iloc[0]
    path = root / row.resolved_checkpoint
    loader = load_foundations_checkpoint if method in METHODS['foundations'] else load_adaptation_checkpoint
    kwargs = {} if method in METHODS['foundations'] else {'merge': True}
    result = loader(path, row.checkpoint_sha256, device = 'cpu', **kwargs)
    return (result[0] if isinstance(result, (tuple, list)) else result).eval()


def new_student(control, seed):
    configure_seed(seed)
    model = copy.deepcopy(control)
    for layer in model.modules():
        if hasattr(layer, 'reset_parameters'):
            layer.reset_parameters()
    return model.requires_grad_(True).train()


def kd_loss(logits, target, labels):
    temperature, alpha = 4.0, 0.5
    hard = F.cross_entropy(logits, labels)
    soft = F.kl_div(F.log_softmax(logits / temperature, dim = 1),
                    F.softmax(target / temperature, dim = 1), reduction = 'batchmean') * temperature ** 2
    return (1 - alpha) * hard + alpha * soft


def train_student(root, registry, control, datasets, val_frame, device, out, method, seed, lr):
    model = new_student(control, seed)
    initial_hash = state_sha256(model.state_dict())
    model = model.to(device)
    loaders = make_loaders(datasets, seed = seed, batch_size = 64)
    teacher = None
    if method == 'distilled_student':
        teacher = load_source(root, registry, 'full_depth_dependent', seed).to(device).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr = lr, weight_decay = 0.01)
    best_key, best_state, history, step = None, None, [], 0
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(10):
        model.train()
        loss_sum, count = 0., 0
        for x, y, _ in loaders['train']:
            optimizer.param_groups[0]['lr'] = lr * learning_rate_factor(step, len(loaders['train']), 10, warmup = True)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            if teacher is None:
                loss = F.cross_entropy(logits, y)
            else:
                with torch.no_grad():
                    target = teacher(x)
                loss = kd_loss(logits, target, y)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss.')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite = True)
            optimizer.step()
            count += len(y)
            loss_sum += loss.item() * len(y)
            step += 1
        _, report = predict_classifier(model, loaders['val'], device, val_frame, method, seed)
        key = (float(report['macro_f1']), -float(report['loss']), -epoch)
        history.append({'epoch': epoch + 1, 'train_loss': loss_sum / count, 'macro_f1': key[0], 'val_loss': -key[1]})
        if best_key is None or key > best_key:
            best_key = key
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f'{method} seed {seed} lr {lr} epoch {epoch + 1}/10 | F1 {key[0]:.4f}', flush = True)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    model.load_state_dict(best_state)
    model = model.cpu().eval()
    stem = f'{method}_{seed}_{lr}'
    path = out / f'{stem}_best.pt'
    torch.save(best_state, path)
    pd.DataFrame(history).to_csv(out / f'{stem}_history.csv', index = False)
    row = {'method': method, 'seed': seed, 'learning_rate': lr, 'best_epoch': 1 - best_key[2],
           'val_macro_f1': best_key[0], 'val_loss': -best_key[1], 'training_loop_seconds': elapsed,
           'initial_state_sha256': initial_hash, 'checkpoint_path': path.relative_to(root).as_posix(),
           'checkpoint_sha256': file_sha256(path)}
    return model, best_key, row


def train_students(root, registry, datasets, prepared, device, out):
    control = load_source(root, registry, 'scratch_cnn', 0)
    trials, selected, models = [], {}, {}
    for method in STUDENTS:
        seed_zero = {}
        for lr in (0.001, 0.0003):
            fit = train_student(root, registry, control, datasets, prepared.split('val'), device, out, method, 0, lr)
            seed_zero[lr] = fit
            trials.append(fit[2])
            pd.DataFrame(trials).to_csv(out / 'student_trials.csv', index = False)
        lr = max(seed_zero, key = lambda rate: (*seed_zero[rate][1], -rate))
        fits = {0: seed_zero[lr]}
        for seed in (1, 2):
            fit = train_student(root, registry, control, datasets, prepared.split('val'), device, out, method, seed, lr)
            fits[seed] = fit
            trials.append(fit[2])
            pd.DataFrame(trials).to_csv(out / 'student_trials.csv', index = False)
        for seed, (model, _, row) in fits.items():
            models[method, seed], selected[method, seed] = model, row
    for seed in TRAINING_SEEDS:
        assert selected[STUDENTS[0], seed]['initial_state_sha256'] == selected[STUDENTS[1], seed]['initial_state_sha256']
    pd.DataFrame(selected.values()).to_csv(out / 'selected_students.csv', index = False)
    return models, selected


def quantize_model(model, setting, datasets, example):
    from torch.ao.quantization import (QConfig, QConfigMapping, default_dynamic_qconfig,
                                       default_observer, default_weight_observer, default_per_channel_weight_observer)
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    if setting not in QUANTIZED:
        raise ValueError(setting)
    model = copy.deepcopy(model).cpu().eval()
    if setting == 'dynamic_int8':
        mapping = QConfigMapping().set_global(None).set_object_type(nn.Linear, default_dynamic_qconfig)
    else:
        weight = default_weight_observer if setting == 'static_int8_per_tensor' else default_per_channel_weight_observer
        mapping = QConfigMapping().set_global(QConfig(activation = default_observer, weight = weight))
    model = prepare_fx(model, mapping, (example,))
    if setting != 'dynamic_int8':
        with torch.no_grad():
            for i, (x, _, _) in enumerate(make_loaders(datasets, seed = 0, batch_size = 64)['train']):
                if i == 5:
                    break
                model(x)
    model = convert_fx(model).eval()
    with torch.no_grad():
        assert torch.isfinite(model(example)).all()
    weights = []
    for name, module in model.named_modules():
        weight_fn = getattr(module, 'weight', None)
        if callable(weight_fn):
            weight = weight_fn()
            if isinstance(weight, torch.Tensor) and weight.is_quantized:
                weights.append({'layer': name, 'dtype': str(weight.dtype), 'qscheme': str(weight.qscheme()), 'count': weight.numel()})
    expected = 'per_channel' if setting == 'static_int8_per_channel' else 'per_tensor'
    if not weights or not all(expected in w['qscheme'] for w in weights):
        raise ValueError(f'Unexpected quantized weights for {setting}: {weights}')
    return model, weights
