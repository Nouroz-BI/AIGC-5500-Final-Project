'''Reproduce all 36 Notebook 05 candidates, keeping original results untouched.'''

import argparse
import json
import os
import platform
import shutil
import sys
import uuid
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from src.compression import (ORIGINAL_RUN, METHODS, STUDENTS, QUANTIZED, ENGINE,
                             resolve_sources, load_source, train_students, quantize_model)
from src.config import TRAINING_SEEDS
from src.experiment_data import load_experiment_data, make_loaders, TEAM_MANIFEST_SHA256
from src.preparation import file_sha256
from src.training import predict_classifier


def write_json(path, value):
    path.write_text(json.dumps(value, indent = 2, allow_nan = False) + '\n', encoding = 'utf-8')


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('--check-only', action = 'store_true')
    parser.add_argument('--device', choices = ('auto', 'cpu', 'cuda'), default = 'auto')
    args = parser.parse_args()
    registry = resolve_sources(ROOT)
    print(registry[['method', 'seed', 'resolved_checkpoint']].to_string(index = False))
    prepared, datasets = load_experiment_data(ROOT / 'data/processed/realwaste', ROOT / 'data/raw/realwaste-main/RealWaste')
    assert set(datasets) == {'train', 'holdout', 'val'}
    original = ROOT / ORIGINAL_RUN
    protocol = json.loads((original / 'protocol.json').read_text(encoding = 'utf-8'))
    if prepared.metadata['manifest_file_sha256'] != TEAM_MANIFEST_SHA256 or not registry.manifest_file_sha256.eq(TEAM_MANIFEST_SHA256).all():
        raise ValueError('Manifest identity mismatch.')
    if prepared.metadata['normalization'] != protocol['data']['normalization'] or prepared.metadata['image_size'] != protocol['data']['image_size']:
        raise ValueError('Original normalization or resolution mismatch.')
    if ENGINE not in torch.backends.quantized.supported_engines:
        raise RuntimeError(f'oneDNN unavailable: {torch.backends.quantized.supported_engines}')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable.')
    print(f'21 original source hashes verified. Development data and oneDNN ready. Device: {device}')
    if args.check_only:
        return
    out = ROOT / 'results/compression_cost' / ('run_repro_' + uuid.uuid4().hex[:12])
    out.mkdir(parents = True, exist_ok = False)
    print(f'Reproduction folder: {out.relative_to(ROOT)}', flush = True)
    (out / 'cpu_benchmark').mkdir()
    # Preserve the source protocol, supplementing it with the executed notebook settings.
    protocol['method'].update({'static_calibration_batches': 5, 'benchmark_repeats': 2, 'warmup_inputs': 30, 'timed_inputs': 300})
    protocol['reproduction'] = {'source_run': ORIGINAL_RUN.as_posix(), 'test_evaluated': False,
                                'training_device': str(device), 'source_protocol_sha256': file_sha256(original / 'protocol.json'),
                                'implementation_sha256': {p: file_sha256(ROOT / p) for p in ('src/compression.py', 'scripts/prepare_compression.py')}}
    write_json(out / 'protocol.json', protocol)
    protocol_hash = file_sha256(out / 'protocol.json')
    write_json(out / 'environment.json', {'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__,
                                         'training_device': str(device), 'cuda_device': torch.cuda.get_device_name(0) if device.type == 'cuda' else None})
    registry.to_csv(out / 'source_registry.csv', index = False)
    shutil.copyfile(original / 'benchmark_inputs.json', out / 'benchmark_inputs.json')
    students, selected = train_students(ROOT, registry, datasets, prepared, device, out)
    torch.set_num_threads(1)
    torch.backends.quantized.engine = ENGINE
    loaders = make_loaders(datasets, seed = 0, batch_size = 64)
    example = datasets['train'][0][0].unsqueeze(0)
    rows, metrics, audits, quant_details, parity = [], [], [], [], []
    keys = list(zip(registry.method, registry.seed)) + [(m, s) for m in STUDENTS + QUANTIZED for s in TRAINING_SEEDS]
    for method, seed in keys:
        seed = int(seed)
        if method in STUDENTS:
            model = students[method, seed]
            source_hash = selected[method, seed]['checkpoint_sha256']
        else:
            source_method = 'full_depth_dependent' if method in QUANTIZED else method
            model = load_source(ROOT, registry, source_method, seed)
            source_hash = registry.loc[(registry.method == source_method) & (registry.seed == seed), 'checkpoint_sha256'].iloc[0]
            if method in QUANTIZED:
                model, weights = quantize_model(model, method, datasets, example)
                quant_details.append({'method': method, 'seed': seed, 'engine': ENGINE,
                                      'quantized_weight_count': sum(w['count'] for w in weights), 'weight_details': json.dumps(weights)})
                pd.DataFrame(quant_details).to_csv(out / 'quantization_details.csv', index = False)
        model = model.cpu().eval()
        state_path = out / 'cpu_benchmark' / f'{method}_{seed}_state.pt'
        artifact = out / 'cpu_benchmark' / f'{method}_{seed}.pt'
        torch.save(model.state_dict(), state_path)
        with torch.inference_mode():
            torch.jit.trace(model, example).save(str(artifact))
            deployed = torch.jit.load(str(artifact), map_location = 'cpu').eval()
            real_batch = next(iter(loaders['val']))[0][:8]
            torch.testing.assert_close(deployed(example), model(example))
            torch.testing.assert_close(deployed(real_batch), model(real_batch))
        artifact_hash = file_sha256(artifact)
        for split in ('val', 'holdout'):
            frame, report = predict_classifier(deployed, loaders[split], torch.device('cpu'), prepared.split(split), method, seed)
            # Match Notebook 05 prediction schema for the benchmark and future trust audit.
            frame = frame.rename(columns = {'model_id': 'method', 'y_true': 'label', 'y_pred': 'prediction',
                                             **{f'logits_{i}': f'logit_{i}' for i in range(9)},
                                             **{f'probability_{i}': f'prob_{i}' for i in range(9)}})
            frame['confidence'] = frame[[f'prob_{i}' for i in range(9)]].max(axis = 1)
            frame['run_id'] = out.name
            frame['manifest_file_sha256'] = TEAM_MANIFEST_SHA256
            frame['artifact_sha256'] = artifact_hash
            frame['protocol_sha256'] = protocol_hash
            frame.to_csv(out / f'{method}_{seed}_{split}_predictions.csv', index = False)
            prior = pd.read_csv(original / f'{method}_{seed}_{split}_predictions.csv')
            prior['image_id'] = prior['image_id'].str.replace(chr(92), '/', regex = False)
            frame['image_id'] = frame['image_id'].str.replace(chr(92), '/', regex = False)
            joined = frame[['image_id', 'label', 'prediction']].merge(
                prior[['image_id', 'label', 'prediction']], on = 'image_id',
                suffixes = ('_new', '_original'), validate = 'one_to_one',
            )
            if len(joined) != len(frame) or len(joined) != len(prior) or not joined.label_new.eq(joined.label_original).all():
                raise ValueError(f'Original prediction identities differ: {method}, {seed}, {split}')
            parity.append({'method': method, 'seed': seed, 'split': split, 'n': len(joined),
                           'prediction_mismatches': int(joined.prediction_new.ne(joined.prediction_original).sum())})
            pd.DataFrame(parity).to_csv(out / 'original_prediction_comparison.csv', index = False)
            if split == 'val':
                textile = next(r for r in report['audit_rows'] if r['slice'] == 'all' and r['class_name'] == 'Textile Trash')
                metrics.append({'method': method, 'seed': seed, 'accuracy': report['accuracy'], 'macro_f1': report['macro_f1'],
                                'textile_recall': textile['recall'], 'textile_tp': textile['tp'], 'textile_support': textile['support'],
                                'serialized_mb': state_path.stat().st_size / 1e6, 'deployable_artifact_mb': artifact.stat().st_size / 1e6})
                audits.extend({'method': method, 'seed': seed, **r} for r in report['audit_rows'])
        rows.append({'method': method, 'seed': seed, 'artifact_path': artifact.relative_to(ROOT).as_posix(),
                     'artifact_sha256': artifact_hash, 'state_path': state_path.relative_to(ROOT).as_posix(),
                     'state_sha256': file_sha256(state_path), 'source_checkpoint_sha256': source_hash,
                     'manifest_file_sha256': TEAM_MANIFEST_SHA256, 'protocol_sha256': protocol_hash})
        pd.DataFrame(rows).to_csv(out / 'deployment_registry.csv', index = False)
        pd.DataFrame(metrics).to_csv(out / 'per_seed_results.csv', index = False)
        pd.DataFrame(audits).to_csv(out / 'slice_audits.csv', index = False)
        print(f'{method} seed {seed} exported ({len(rows)}/36)', flush = True)
        del deployed, model
    assert len(rows) == 36
    write_json(out / 'completion.json', {'complete': True, 'registered_candidates': len(rows), 'test_evaluated': False,
                                        'reference_benchmark_completed': False})
    print(f'Completed: {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
