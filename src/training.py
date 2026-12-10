'''
Reusable classifier training and aligned predictions for the shared image Dataset.

Classifier weights use train only; validation selects the saved epoch. Holdout
prediction is a separate inference call after the selected settings are known.
'''

# Import required libraries
import math
import time

import pandas as pd
import torch
from torch import nn

from src.artifacts import state_sha256
from src.config import CLASS_NAMES
from src.evaluation import classification_report
from src.preparation import object_sha256


def synchronize(device):
    '''Include queued CUDA work in elapsed training-loop measurements.'''

    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def learning_rate_factor(step, steps_per_epoch, epochs, warmup = True):
    '''Keep the cosine phase identical; disable only the first-epoch warm-up ramp.'''

    if step < steps_per_epoch:
        return (step + 1) / steps_per_epoch if warmup else 1.0
    remaining = max(1, (epochs - 1) * steps_per_epoch - 1)
    progress = (step - steps_per_epoch) / remaining
    return 0.5 * (1 + math.cos(math.pi * progress))


def predict_classifier(model, loader, device, frame, model_id, seed):
    '''Return row-aligned logits/probabilities and metrics without fitting anything.'''

    frame = frame.reset_index(drop = True)
    model.eval()
    logits_all, labels_all, identities = [], [], []
    loss_sum = 0.0

    with torch.inference_mode():
        for images, labels, image_ids in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            if logits.shape != (len(labels), len(CLASS_NAMES)):
                raise ValueError('Classifier must produce nine aligned logits per image.')
            if not torch.isfinite(logits).all():
                raise ValueError('Classifier produced nonfinite logits.')
            loss_sum += nn.functional.cross_entropy(logits, labels, reduction = 'sum').item()
            logits_all.append(logits.detach().float().cpu())
            labels_all.extend(labels.cpu().tolist())
            identities.extend(image_ids)

    if identities != frame['image_id'].tolist() or labels_all != frame['label'].tolist():
        raise ValueError('Predictions are not aligned with the frozen evaluation manifest.')

    logits = torch.cat(logits_all)
    probabilities = logits.softmax(dim = 1)
    predictions = logits.argmax(dim = 1).tolist()
    table = pd.DataFrame({
        'image_id': identities, 'split': frame['split'].tolist(),
        'model_id': model_id, 'seed': seed, 'y_true': labels_all, 'y_pred': predictions,
        'is_rare': frame['is_rare'].tolist(), 'low_contrast': frame['low_contrast'].tolist(),
    })
    for index in range(len(CLASS_NAMES)):
        table[f'logits_{index}'] = logits[:, index].tolist()
        table[f'probability_{index}'] = probabilities[:, index].tolist()

    report = classification_report(
        labels_all, predictions, CLASS_NAMES, low_contrast = frame['low_contrast'].tolist(),
    )
    report['loss'] = loss_sum / len(frame)
    return table, report


def train_classifier(model, train_loader, val_loader, val_frame, device, config):
    '''Train all declared epochs; select macro F1, lower loss, then earlier epoch.'''

    optimizer = torch.optim.AdamW(
        model.parameters(), lr = config['learning_rate'], weight_decay = config['weight_decay'],
    )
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
            for group in optimizer.param_groups:
                group['lr'] = config['learning_rate'] * factor

            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none = True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss.')
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(
                model.parameters(), max_norm = config['gradient_clip'], error_if_nonfinite = True,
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
            'textile_support': textile['support'], 'last_learning_rate': group['lr'],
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
    model.load_state_dict(best_state)
    return {
        'history': history, 'best': best_metrics, 'state_dict': best_state,
        'initial_state_sha256': initial_sha, 'epoch_order_sha256': orders,
        'training_loop_seconds': elapsed,
    }


def tiny_batch_check(model_factory, train_dataset, device, seed, steps = 200):
    '''Check finite updates and memorize one retained training image per material.'''

    from src.experiment_data import configure_seed

    configure_seed(seed)
    representatives = {}
    for index, row in enumerate(train_dataset.records):
        representatives.setdefault(int(row['label']), index)
    if set(representatives) != set(range(len(CLASS_NAMES))):
        raise ValueError('Tiny-batch check requires every material in retained train.')

    samples = [train_dataset[representatives[label]] for label in sorted(representatives)]
    images = torch.stack([item[0] for item in samples]).to(device)
    labels = torch.tensor([item[1] for item in samples], dtype = torch.long, device = device)
    model = model_factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr = 0.003, weight_decay = 0.0)
    initial = state_sha256(dict(model.named_parameters()))
    history = []

    for step in range(steps):
        model.train()
        optimizer.zero_grad(set_to_none = True)
        logits = model(images)
        if logits.shape != (len(labels), len(CLASS_NAMES)) or not torch.isfinite(logits).all():
            raise ValueError('Invalid tiny-batch logits.')
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all()
               for parameter in model.parameters() if parameter.requires_grad):
            raise ValueError('Missing or nonfinite tiny-batch gradients.')
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite = True)
        optimizer.step()
        history.append({'step': step + 1, 'train_loss': float(loss.item())})

    model.eval()
    with torch.inference_mode():
        logits = model(images)
        final_loss = float(nn.functional.cross_entropy(logits, labels).item())
        accuracy = float(logits.argmax(dim = 1).eq(labels).float().mean().item())
    changed = state_sha256(dict(model.named_parameters())) != initial
    passed = changed and accuracy == 1.0 and final_loss <= 0.15
    summary = {
        'images': len(samples), 'steps': steps, 'final_loss': final_loss,
        'training_batch_accuracy': accuracy, 'parameters_updated': changed, 'passed': passed,
        'image_ids': [item[2] for item in samples],
        'scope': 'diagnostic_train_only_not_a_comparison_run',
    }
    return summary, history
