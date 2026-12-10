'''
Matched, cached resolution pilots; no test or holdout model predictions.

The timed epoch loop includes training, validation and batch image loading.
Normalization fitting, model setup and exports are outside that time measure.
'''

# Configure CUDA determinism before creating a device context
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

# Import required libraries
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
from PIL import __version__ as pillow_version
import torch
from torch import nn
from torch.utils.data import DataLoader

# Import shared project modules
from src.config import CLASS_NAMES
from src.evaluation import classification_report
from src.image_data import RealWasteDataset, fit_normalization
from src.models import ScratchCNN
from src.preparation import file_sha256, object_sha256
from src.utils import save_table, set_seed


def _validate(model, loader, device):
    '''Collect aligned validation predictions and sample-weighted loss.'''

    model.eval()
    truth, predictions, identities = [], [], []
    loss_sum = 0.0

    with torch.inference_mode():
        for images, labels, image_ids in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)

            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite validation logits.')

            loss_sum += nn.functional.cross_entropy(logits, labels, reduction = 'sum').item()
            truth.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim = 1).cpu().tolist())
            identities.extend(image_ids)

    return (
        loss_sum / len(truth),
        classification_report(truth, predictions, CLASS_NAMES),
        identities,
    )


def _train_pilot(records, image_root, image_size, device, epochs, batch_size, seed):
    '''Fit from scratch and select an epoch by macro F1, lower loss, then earlier epoch.'''

    set_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    normalization = fit_normalization(records, image_root, image_size)
    train_rows = [row for row in records if row['split'] == 'train']
    val_rows = [row for row in records if row['split'] == 'val']

    # Independent loader randomness preserves matched model initialization
    train_loader = DataLoader(
        RealWasteDataset(train_rows, image_root, image_size, normalization),
        batch_size = batch_size, shuffle = True, num_workers = 0,
        generator = torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        RealWasteDataset(val_rows, image_root, image_size, normalization),
        batch_size = batch_size, shuffle = False, num_workers = 0,
    )
    model = ScratchCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr = 0.001, weight_decay = 0.01)
    history, best_state, best = [], None, None
    total_steps = epochs * len(train_loader)
    step = 0

    if device.type == 'cuda':
        torch.cuda.synchronize()

    started = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        loss_sum, correct, examples = 0.0, 0, 0

        for images, labels, _ in train_loader:
            # One epoch of linear warm-up followed by cosine decay
            warmup = len(train_loader)
            factor = (
                (step + 1) / warmup if step < warmup
                else 0.5 * (1 + math.cos(
                    math.pi * (step - warmup) / max(1, total_steps - warmup - 1)
                ))
            )

            for group in optimizer.param_groups:
                group['lr'] = 0.001 * factor

            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none = True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)

            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss.')

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm = 1.0, error_if_nonfinite = True)
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            correct += int(logits.argmax(dim = 1).eq(labels).sum().item())
            examples += len(labels)
            step += 1

        val_loss, report, identities = _validate(model, val_loader, device)

        if identities != [row['image_id'] for row in val_rows]:
            raise ValueError('Validation prediction identities are misaligned.')

        textile = report['audit_rows'][CLASS_NAMES.index('Textile Trash')]
        row = {
            'epoch': epoch + 1, 'train_loss': loss_sum / examples,
            'train_accuracy': correct / examples, 'val_loss': val_loss,
            'macro_f1': report['macro_f1'], 'accuracy': report['accuracy'],
            'textile_recall': textile['recall'], 'textile_support': textile['support'],
            'textile_ci95_low': textile['recall_ci95_low'],
            'textile_ci95_high': textile['recall_ci95_high'],
        }
        history.append(row)
        score = (row['macro_f1'], -val_loss, -(epoch + 1))

        if best is None or score > best:
            best, best_row = score, dict(row)
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }

        print(
            f'{image_size}px epoch {epoch + 1}/{epochs}: '
            f'macro F1={row["macro_f1"]:.4f}, textile recall={row["textile_recall"]:.4f}',
            flush = True,
        )

    if device.type == 'cuda':
        torch.cuda.synchronize()

    return best_row, history, best_state, normalization, time.perf_counter() - started


def run_resolution_pilots(
    records, image_root, output_dir, provenance, require_cuda = True,
    epochs = 3, batch_size = 64, seed = 0, device = 'auto',
):
    '''Run matched pilots; use device = 'cpu' for hardware-independent smoke tests.'''

    # Automatic selection keeps official runs on CUDA; explicit CPU keeps tests portable
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    device = torch.device(device)

    if require_cuda and device.type != 'cuda':
        raise RuntimeError(
            'Run the approved resolution pilots in the MSI CUDA environment. '
            'CPU smoke tests cannot satisfy the required GPU timing condition.'
        )

    # Model weights and statistics never consume holdout, test or excluded records
    active = [row for row in records if row['split'] in ('train', 'val')]

    if set(row['split'] for row in active) != {'train', 'val'}:
        raise ValueError('Pilots require retained training and validation records.')

    hardware = (
        torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor()
    )
    protocol = {
        'seed': seed, 'epochs': epochs, 'batch_size': batch_size,
        'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01,
        'warmup_epochs': 1, 'schedule': 'linear_warmup_then_cosine',
        'gradient_clip': 1.0, 'num_workers': 0,
        'normalization': 'retained_train_rgb_population_mean_std',
        'selection': 'macro_f1_then_lower_loss_then_earlier_epoch',
        'device_type': device.type, 'hardware': hardware,
        'python': platform.python_version(), 'torch': str(torch.__version__),
        'numpy': np.__version__, 'platform': platform.platform(),
        'pillow': pillow_version, 'cuda_runtime': torch.version.cuda,
        'cudnn_version': torch.backends.cudnn.version(),
        'cpu_threads': torch.get_num_threads(),
        'source_sha256': provenance['source_sha256'],
        'input_records_sha256': object_sha256(active),
    }
    signature = object_sha256(protocol)
    folder = Path(output_dir) / signature[:16]
    folder.mkdir(parents = True, exist_ok = True)
    results = []

    for image_size in (64, 128):
        result_path = folder / f'pilot_{image_size}.json'
        checkpoint_path = folder / f'pilot_{image_size}.pt'

        if result_path.exists():
            result = json.loads(result_path.read_text(encoding = 'utf-8'))

            if (
                result.get('protocol_sha256') != signature
                or result.get('result_payload_sha256') != object_sha256({
                    key: value for key, value in result.items() if key != 'result_payload_sha256'
                })
                or not checkpoint_path.is_file()
                or file_sha256(checkpoint_path) != result['checkpoint_sha256']
                or file_sha256(folder / f'history_{image_size}.csv')
                != result['history_sha256']
            ):
                raise ValueError('Cached pilot artifacts differ; inspect the run folder.')

            print(f'Reusing verified {image_size}px pilot.', flush = True)
        else:
            if checkpoint_path.exists():
                raise ValueError('Incomplete pilot artifacts exist; inspect before a new run.')

            started = time.perf_counter()
            best, history, state, normalization, elapsed = _train_pilot(
                active, image_root, image_size, device, epochs, batch_size, seed,
            )
            torch.save({
                'state_dict': state, 'architecture': 'ScratchCNN',
                'image_size': image_size, 'class_names': list(CLASS_NAMES),
                'normalization': normalization, 'protocol': protocol,
            }, checkpoint_path)
            save_table(history, f'history_{image_size}', folder = str(folder))
            result = dict(best, **{
                'image_size': image_size, 'elapsed_seconds': elapsed,
                'total_pilot_seconds': time.perf_counter() - started,
                'normalization': normalization, 'device_type': device.type,
                'hardware': hardware, 'protocol': protocol,
                'protocol_sha256': signature, 'provenance': provenance,
                'checkpoint_sha256': file_sha256(checkpoint_path),
                'history_sha256': file_sha256(folder / f'history_{image_size}.csv'),
            })
            result['result_payload_sha256'] = object_sha256(result)
            result_path.write_text(
                json.dumps(result, indent = 2, allow_nan = False) + '\n', encoding = 'utf-8',
            )

        results.append(result)

    return results, folder


def choose_resolution(results):
    '''Apply the approved promotion rule without changing its thresholds after results.'''

    if len(results) != 2 or {row['image_size'] for row in results} != {64, 128}:
        raise ValueError('Both 64px and 128px pilots are required.')

    small = next(row for row in results if row['image_size'] == 64)
    large = next(row for row in results if row['image_size'] == 128)

    if any(row['device_type'] != 'cuda' for row in results):
        raise ValueError('Official resolution selection requires both GPU pilots.')

    if small['protocol_sha256'] != large['protocol_sha256']:
        raise ValueError('Pilot splits, settings, code or hardware differ.')

    protocol = small['protocol']

    if (protocol['seed'], protocol['epochs'], protocol['batch_size']) != (0, 3, 64):
        raise ValueError('Official pilots require seed 0, three epochs and batch 64.')

    checks = {
        'macro_f1_gain_at_least_0_03': large['macro_f1'] - small['macro_f1'] >= 0.03 - 1e-12,
        'textile_recall_not_lower': large['textile_recall'] >= small['textile_recall'],
        'gpu_epoch_loop_at_most_180_seconds': large['elapsed_seconds'] <= 180,
    }

    return {
        'selected_size': 128 if all(checks.values()) else 64,
        'rule': 'Keep 64 unless all three predeclared promotion conditions hold.',
        'checks': checks, 'macro_f1_gain': large['macro_f1'] - small['macro_f1'],
        'gpu_pilots': True, 'protocol_sha256': small['protocol_sha256'],
    }
