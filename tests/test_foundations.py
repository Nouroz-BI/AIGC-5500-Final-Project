'''Exercise real training, selection, caching, exports and notebook execution on CPU fixtures.'''

# Import required libraries
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.data import audit_images, assign_splits, add_contrast_groups
from src.config import CLASS_NAMES
from src.experiment_data import make_loaders
from src.foundations import (
    create_study, default_protocol, export_holdout, load_foundations_checkpoint,
    run_comparisons, run_foundations_model, run_sanity_checks,
    run_tuning, select_configurations, validate_protocol,
    FoundationRun,
)
from src.foundations_models import build_foundations_model
from src.foundations_reporting import (
    export_foundations_results, make_checkpoint_bundle, validate_paired_runs,
)
from src.image_data import fit_normalization, RealWasteDataset
from src.preparation import export_prepared, object_sha256
from src.training import learning_rate_factor, predict_classifier


class FoundationsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.project = Path(__file__).resolve().parents[1]
        shutil.copytree(self.project / 'src', self.root / 'src',
                        ignore = shutil.ignore_patterns('__pycache__'))
        self.images = self.root / 'data' / 'raw' / 'realwaste-main' / 'RealWaste'
        colors = [(210, 30, 30), (30, 210, 30), (30, 30, 210), (210, 210, 30),
                  (210, 30, 210), (30, 210, 210), (150, 80, 20), (80, 20, 150), (20, 150, 80)]
        for label, name in enumerate(CLASS_NAMES):
            folder = self.images / name
            folder.mkdir(parents = True)
            for index in range(10):
                pixels = np.random.RandomState(label * 100 + index).randint(
                    0, 10, (12, 12, 3), dtype = np.uint8,
                ) + np.array(colors[label], dtype = np.uint8)
                pixels[index % 12, label % 12] = index + label
                Image.fromarray(pixels).save(folder / f'{index:02}.png')
        rows = add_contrast_groups(assign_splits(audit_images(self.images, 64)))
        metadata = {
            'image_size': 64, 'normalization': fit_normalization(rows, self.images, 64),
            'source': {'archive_sha256': 'constructed-fixture-only'},
            'config_sha256': object_sha256({'fixture': True}),
            'resolution_decision': {'selected_size': 64, 'evidence_path': 'fixture-only.json'},
            'duplicate_audit': {
                'policy': 'exact_pixels_and_confirmed_visual_v1', 'policy_applied': True,
                'exhaustive_visual_review': False, 'reviewed_pairs': 0, 'candidate_pairs': 0,
            },
        }
        self.prepared_dir = self.root / 'data' / 'processed' / 'realwaste'
        self.prepared = export_prepared(rows, self.prepared_dir, metadata)
        self.datasets = {
            split: RealWasteDataset(self.prepared.split(split), self.images, 64,
                                    self.prepared.metadata['normalization'])
            for split in ('train', 'holdout', 'val')
        }
        self.protocol = default_protocol()
        self.protocol.update(purpose = 'constructed_smoke_only', epochs = 1, batch_size = 18)
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.study = create_study(self.root, self.prepared, self.datasets, 'cpu', self.protocol)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)
        self.temporary.cleanup()

    def test_official_protocol_cannot_be_shortened(self):
        changed = default_protocol()
        changed['epochs'] = 1
        with self.assertRaisesRegex(ValueError, 'frozen protocol'):
            validate_protocol(changed)
        validate_protocol(self.protocol)

    def test_ablation_changes_only_the_initial_ramp(self):
        full = [learning_rate_factor(step, 4, 3, True) for step in range(12)]
        ablated = [learning_rate_factor(step, 4, 3, False) for step in range(12)]
        self.assertEqual(full[0], 0.25)
        self.assertEqual(ablated[:4], [1.0] * 4)
        self.assertEqual(full[4:], ablated[4:])
        self.assertEqual(full[-1], 0.0)

    def test_baseline_produces_nine_finite_logits(self):
        images, _, _ = next(iter(make_loaders(self.datasets, 0, 9)['train']))
        logits = build_foundations_model('pooled_mlp')(images)
        self.assertEqual(tuple(logits.shape), (9, 9))
        self.assertTrue(torch.isfinite(logits).all())

    def test_training_checkpoint_reloads_and_cache_skips_fitting(self):
        with redirect_stdout(io.StringIO()):
            run = run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)
        model, payload = load_foundations_checkpoint(
            self.root / run.record['checkpoint_path'], run.record['checkpoint_sha256'],
        )
        loader = make_loaders(self.datasets, 0, 18)['val']
        table, report = predict_classifier(model, loader, torch.device('cpu'),
                                           self.prepared.split('val'), 'baseline_mlp', 0)
        self.assertEqual(table['image_id'].tolist(),
                         self.prepared.split('val')['image_id'].tolist())
        self.assertAlmostEqual(report['loss'], run.record['val_report']['loss'], places = 6)
        with patch('src.foundations.train_classifier', side_effect = AssertionError('retrained')):
            with redirect_stdout(io.StringIO()):
                cached = run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)
        self.assertTrue(cached.reused)
        self.assertEqual(payload['data_identity']['normalization'],
                         self.prepared.metadata['normalization'])

    def test_missing_checkpoint_is_rejected_without_retraining(self):
        with redirect_stdout(io.StringIO()):
            run = run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)
        (self.root / run.record['checkpoint_path']).unlink()
        with patch('src.foundations.train_classifier', side_effect = AssertionError('retrained')):
            with self.assertRaisesRegex(ValueError, 'Missing or changed artifact'):
                run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)

    def test_orphan_checkpoint_is_rejected_before_fitting(self):
        with redirect_stdout(io.StringIO()):
            run = run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)
        shutil.rmtree(run.folder)
        with patch('src.foundations.train_classifier', side_effect = AssertionError('retrained')):
            with self.assertRaisesRegex(ValueError, 'Unregistered checkpoint'):
                run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)

    def test_incomplete_run_folder_is_rejected_without_fitting(self):
        with redirect_stdout(io.StringIO()):
            run = run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)
        (run.folder / 'run.json').unlink()
        with patch('src.foundations.train_classifier', side_effect = AssertionError('retrained')):
            with self.assertRaisesRegex(ValueError, 'Incomplete run'):
                run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)

    def test_selection_uses_validation_and_predeclared_tie_breaks(self):
        cases = [
            ((0.4, 0.8, 1), (0.5, 0.9, 2), 0.0003),
            ((0.5, 0.9, 1), (0.5, 0.8, 2), 0.0003),
            ((0.5, 0.8, 1), (0.5, 0.8, 2), 0.001),
            ((0.5, 0.8, 1), (0.5, 0.8, 1), 0.0003),
        ]
        for left, right, expected in cases:
            trials = []
            for method in ('baseline_mlp', 'scratch_cnn'):
                for lr, (f1, loss, epoch) in zip((0.001, 0.0003), (left, right)):
                    trials.append(FoundationRun(self.root, {
                        'config': {'method': method, 'learning_rate': lr},
                        'val_report': {'macro_f1': f1, 'loss': loss},
                        'best': {'epoch': epoch},
                        'holdout_report': {'macro_f1': 1.0 if lr == 0.001 else 0.0},
                    }, False))
            chosen = select_configurations(trials)
            self.assertTrue(all(run.record['config']['learning_rate'] == expected
                                for run in chosen.values()))

    def test_changed_raw_bytes_are_rejected_before_a_new_study(self):
        image_id = self.prepared.split('val').iloc[0]['image_id']
        path = self.images / image_id
        path.write_bytes(path.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'image bytes changed'):
            create_study(self.root, self.prepared, self.datasets, 'cpu', self.protocol)

    def test_input_change_during_a_live_study_blocks_cached_reuse(self):
        with redirect_stdout(io.StringIO()):
            run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)
        image_id = self.prepared.split('train').iloc[0]['image_id']
        path = self.images / image_id
        path.write_bytes(path.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'Raw inputs changed'):
            run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)

    def test_changed_prediction_artifact_is_rejected(self):
        with redirect_stdout(io.StringIO()):
            run = run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)
        path = run.folder / 'val_predictions.csv'
        path.write_bytes(path.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'Missing or changed artifact'):
            run_foundations_model(self.study, 'baseline_mlp', 0, 0.001)

    def test_tuning_never_reads_holdout_and_holdout_export_is_inference_only(self):
        original = RealWasteDataset.__getitem__
        reads = []
        def guarded(dataset, index):
            split = dataset.records[index]['split']
            if split == 'holdout':
                self.assertFalse(torch.is_grad_enabled())
                reads.append(split)
            return original(dataset, index)
        with patch.object(RealWasteDataset, '__getitem__', guarded):
            with redirect_stdout(io.StringIO()):
                trials = run_tuning(self.study)
            self.assertEqual(reads, [])
            selected = select_configurations(trials)
            export_holdout(self.study, selected['baseline_mlp'])
        self.assertEqual(len(reads), len(self.prepared.split('holdout')))

    def test_complete_three_seed_study_reuses_tuning_and_exports_portable_evidence(self):
        with redirect_stdout(io.StringIO()):
            trials = run_tuning(self.study)
            selected = select_configurations(trials)
            runs = run_comparisons(self.study, selected)
        self.assertEqual(len(list((self.study.folder / 'runs').glob('*/run.json'))), 11)
        self.assertEqual(sum(run.reused for run in runs), 2)
        lookup = validate_paired_runs(runs)
        tables = export_foundations_results(self.study, runs, selected)
        self.assertEqual(len(tables['per_seed_metrics']), 9)
        self.assertEqual(len(tables['paired_ablation']), 3)
        self.assertTrue(tables['paired_ablation']['epoch_orders_equal'].all())
        self.assertTrue(tables['slice_summary']['mean'].isna().any())
        self.assertEqual(tables['per_seed_metrics']['textile_support'].unique().tolist(), [1])
        bundle = make_checkpoint_bundle(self.study, runs)
        with ZipFile(bundle) as archive:
            self.assertIsNone(archive.testzip())
            for run in lookup.values():
                self.assertIn(run.record['checkpoint_path'], archive.namelist())
        changed = deepcopy(runs)
        changed[-1].record['epoch_order_sha256'] = ['invalid']
        with self.assertRaisesRegex(ValueError, 'not paired'):
            validate_paired_runs(changed)

    def test_tiny_training_batch_is_memorized(self):
        with redirect_stdout(io.StringIO()):
            table = run_sanity_checks(self.study, steps = 100)
        self.assertTrue(table['passed'].all())
        train_ids = set(self.prepared.split('train')['image_id'])
        self.assertTrue(all(set(values) <= train_ids for values in table['image_ids']))

    def test_full_notebook_executes_and_reruns_without_refitting_comparisons(self):
        notebook = json.loads((self.project / 'notebooks/01_foundations.ipynb').read_text())
        real_sanity = run_sanity_checks
        def smoke_sanity(study, steps = 200):
            return real_sanity(study, steps = 100)
        identity = {
            'TEAM_MANIFEST_SHA256': self.prepared.metadata['manifest_file_sha256'],
            'TEAM_NORMALIZATION_SHA256': object_sha256(self.prepared.metadata['normalization']),
            'TEAM_ARCHIVE_SHA256': 'constructed-fixture-only',
        }
        old_cwd, old_path = Path.cwd(), list(sys.path)
        try:
            os.chdir(self.root)
            with (
                patch.multiple('src.experiment_data', **identity),
                patch('src.experiment_data.torch.cuda.is_available', return_value = False),
                patch('src.foundations.default_protocol', return_value = deepcopy(self.protocol)),
                patch('src.foundations.run_sanity_checks', side_effect = smoke_sanity),
                redirect_stdout(io.StringIO()),
            ):
                for repeat in range(2):
                    namespace = {'__name__': '__main__'}
                    guard = (
                        patch('src.foundations.train_classifier',
                              side_effect = AssertionError('retrained cached comparisons'))
                        if repeat else patch.dict({}, {})
                    )
                    with guard:
                        for index, cell in enumerate(notebook['cells']):
                            if cell['cell_type'] == 'code':
                                source = ''.join(cell['source'])
                                exec(compile(source, f'01_foundations:{index}', 'exec'), namespace)
                    self.assertEqual(len(namespace['tables']['per_seed_metrics']), 9)
                    self.assertTrue(namespace['bundle_path'].is_file())
                    self.assertNotIn('test', namespace['prepared'].splits)
                    self.assertEqual(len(list(namespace['STUDY_DIR'].glob('runs/*/run.json'))), 11)
        finally:
            os.chdir(old_cwd)
            sys.path[:] = old_path


if __name__ == '__main__':
    unittest.main()
