'''
Test the complete preparation contract on constructed images and CPU pilot runs.

Synthetic resolution-selector fixtures test the GPU rule without claiming GPU
measurements. CPU pilot training is a correctness check, not official evidence.
'''

# Import required libraries
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

# Import shared project modules
from src.config import CLASS_NAMES
from src.data import audit_images, assign_splits, add_contrast_groups
from src.image_data import fit_normalization, RealWasteDataset
from src.models import ScratchCNN
from src.preparation import (
    apply_duplicate_policy, export_prepared, image_file_state,
    record_preparation_in_brief, validate_partitions,
)
from src.prepared_data import load_prepared_data
from src.resolution_pilots import choose_resolution, run_resolution_pilots


class PreparationPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.images = self.root / 'images'
        self.images.mkdir()

        # Use unique RGB fixtures in every class, with train/holdout/val/test support
        for label, name in enumerate(CLASS_NAMES):
            folder = self.images / name
            folder.mkdir()

            for index in range(20):
                values = np.random.RandomState(label * 100 + index).randint(
                    0, 256, (12, 12, 3), dtype = np.uint8,
                )
                Image.fromarray(values).save(folder / f'{index:02}.png')

        self.records = audit_images(self.images, image_size = 64)
        self.rows = add_contrast_groups(assign_splits(self.records))
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)
        self.temporary.cleanup()

    def metadata(self):
        return {
            'image_size': 64,
            'normalization': fit_normalization(self.rows, self.images, 64),
            'source': {'archive_sha256': 'constructed-fixture-only'},
            'resolution_decision': {
                'selected_size': 64, 'evidence_path': 'constructed-fixture-only.json',
            },
            'duplicate_audit': {
                'policy': 'exact_pixels_and_confirmed_visual_v1',
                'policy_applied': True, 'exhaustive_visual_review': False,
                'reviewed_pairs': 0, 'candidate_pairs': 0,
            },
        }

    def test_exact_groups_and_visual_components_keep_smallest_id(self):
        rows = [dict(row) for row in self.records]
        rows[1]['pixel_sha256'] = rows[0]['pixel_sha256']
        reviews = [{
            'left_id': rows[1]['image_id'], 'right_id': rows[2]['image_id'],
            'decision': 'duplicate', 'reason': 'Constructed visual-component fixture.',
        }]
        original = deepcopy(rows)
        clean, excluded, evidence = apply_duplicate_policy(rows, reviews)
        self.assertEqual(len(excluded), 2)
        self.assertEqual({row['retained_image_id'] for row in excluded}, {rows[0]['image_id']})
        self.assertEqual(len(clean), len(rows) - 2)
        self.assertIn('left_pixel_sha256', evidence[0])
        self.assertEqual(rows, original)

    def test_conflicting_labels_or_distinct_reviews_stop_deduplication(self):
        rows = deepcopy(self.records)
        rows[20]['pixel_sha256'] = rows[0]['pixel_sha256']
        with self.assertRaisesRegex(ValueError, 'conflicting labels'):
            apply_duplicate_policy(rows, [])

        rows = deepcopy(self.records)
        rows[1]['pixel_sha256'] = rows[0]['pixel_sha256']
        with self.assertRaisesRegex(ValueError, 'contradicts'):
            apply_duplicate_policy(rows, [{
                'left_id': rows[0]['image_id'], 'right_id': rows[1]['image_id'],
                'decision': 'distinct', 'reason': 'Contradictory fixture.',
            }])

    def test_distinct_reviews_do_not_exclude_unreviewed_images(self):
        clean, excluded, _ = apply_duplicate_policy(self.records, [{
            'left_id': self.records[0]['image_id'], 'right_id': self.records[1]['image_id'],
            'decision': 'distinct', 'reason': 'Constructed distinct fixture.',
        }])
        self.assertEqual(clean, self.records)
        self.assertEqual(excluded, [])

    def test_counts_derive_from_cleaned_inventory(self):
        rows = add_contrast_groups(assign_splits(self.records[1:]))
        result = validate_partitions(rows)
        self.assertEqual(int(result['images'].sum()), 179)
        broken = deepcopy(rows)
        broken[0]['split'] = 'train' if broken[0]['split'] != 'train' else 'test'
        with self.assertRaises(ValueError):
            validate_partitions(broken)

    def test_normalization_never_reads_nontraining_images(self):
        expected = fit_normalization(self.rows, self.images, 64)
        for row in self.rows:
            if row['split'] != 'train':
                (self.images / row['image_id']).unlink()
        self.assertEqual(expected, fit_normalization(self.rows, self.images, 64))

    def test_dataset_and_cnn_support_both_resolutions(self):
        train = [row for row in self.rows if row['split'] == 'train']
        for size in (64, 128):
            normalization = fit_normalization(self.rows, self.images, size)
            image, label, image_id = RealWasteDataset(
                train, self.images, size, normalization,
            )[0]
            self.assertEqual(tuple(image.shape), (3, size, size))
            logits = ScratchCNN()(image.unsqueeze(0))
            self.assertEqual(tuple(logits.shape), (1, 9))
            self.assertTrue(torch.isfinite(logits).all())
            self.assertEqual(image_id, train[0]['image_id'])

    def test_freeze_reload_reuse_and_changed_freeze_rejection(self):
        metadata = self.metadata()
        folder = self.root / 'prepared'
        prepared = export_prepared(self.rows, folder, metadata)
        self.assertEqual(set(prepared.splits), {'train', 'holdout', 'val'})
        self.assertEqual(export_prepared(self.rows, folder, metadata).metadata,
                         prepared.metadata)
        changed = deepcopy(metadata)
        changed['source']['archive_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'different data freeze'):
            export_prepared(self.rows, folder, changed)

    def test_frozen_loader_rejects_false_coverage_and_wrong_training_statistics(self):
        metadata = self.metadata()
        metadata['duplicate_audit']['exhaustive_visual_review'] = True
        with self.assertRaisesRegex(ValueError, 'honest review coverage'):
            export_prepared(self.rows, self.root / 'prepared', metadata)

        metadata = self.metadata()
        metadata['normalization']['image_count'] += 1
        with self.assertRaisesRegex(ValueError, 'retained training'):
            export_prepared(self.rows, self.root / 'prepared', metadata)

    def test_file_state_detects_changed_raw_input(self):
        before = image_file_state(self.images)
        path = self.images / self.records[0]['image_id']
        path.write_bytes(path.read_bytes() + b'changed')
        self.assertNotEqual(before, image_file_state(self.images))

    def test_frozen_loader_rejects_single_backslash_image_ids(self):
        rows = deepcopy(self.rows)
        rows[0]['image_id'] = 'Cardboard' + chr(92) + 'bad.png'
        with self.assertRaisesRegex(ValueError, 'POSIX paths'):
            export_prepared(rows, self.root / 'prepared', self.metadata())

    def pilot_fixture(self):
        protocol = {'seed': 0, 'epochs': 3, 'batch_size': 64}
        return [
            {'image_size': 64, 'device_type': 'cuda', 'protocol': protocol,
             'protocol_sha256': 'fixture', 'macro_f1': 0.50,
             'textile_recall': 0.70, 'elapsed_seconds': 100},
            {'image_size': 128, 'device_type': 'cuda', 'protocol': protocol,
             'protocol_sha256': 'fixture', 'macro_f1': 0.53,
             'textile_recall': 0.70, 'elapsed_seconds': 180},
        ]

    def test_resolution_rule_honors_all_boundaries(self):
        rows = self.pilot_fixture()
        self.assertEqual(choose_resolution(rows)['selected_size'], 128)
        for field, value in [('macro_f1', 0.529), ('textile_recall', 0.69),
                             ('elapsed_seconds', 180.001)]:
            changed = deepcopy(rows)
            changed[1][field] = value
            self.assertEqual(choose_resolution(changed)['selected_size'], 64)
        rows[0]['device_type'] = 'cpu'
        with self.assertRaisesRegex(ValueError, 'GPU pilots'):
            choose_resolution(rows)

    def test_cpu_pilots_train_cache_and_reject_corruption(self):
        # Select a tiny train/validation fixture; no test/holdout records are passed
        tiny = [row for row in self.rows if row['split'] == 'train'][:8]
        tiny += [row for row in self.rows if row['split'] == 'val'][:9]
        # Include a textile validation image so its recall has a defined denominator
        textile = next(row for row in self.rows
                       if row['split'] == 'val' and row['label'] == 7)
        tiny.append(textile)
        results, folder = run_resolution_pilots(
            tiny, self.images, self.root / 'pilots', {'source_sha256': {'fixture': '1'}},
            require_cuda = False, epochs = 1, batch_size = 4, device = 'cpu',
        )
        again, _ = run_resolution_pilots(
            tiny, self.images, self.root / 'pilots', {'source_sha256': {'fixture': '1'}},
            require_cuda = False, epochs = 1, batch_size = 4, device = 'cpu',
        )
        self.assertEqual(results, again)
        self.assertEqual({row['image_size'] for row in results}, {64, 128})
        self.assertTrue(all(row['device_type'] == 'cpu' for row in results))
        with self.assertRaisesRegex(ValueError, 'GPU pilots'):
            choose_resolution(results)
        path = folder / 'pilot_64.pt'
        path.write_bytes(path.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'Cached pilot artifacts'):
            run_resolution_pilots(
                tiny, self.images, self.root / 'pilots', {'source_sha256': {'fixture': '1'}},
                require_cuda = False, epochs = 1, batch_size = 4, device = 'cpu',
            )

    def test_explicit_cpu_selection_overrides_available_cuda(self):
        # Simulate a GPU laptop while checking the runner's device and output metadata
        metrics = {'epoch': 1, 'macro_f1': 0.1, 'textile_recall': 0.0}
        trained = (metrics, [metrics], {'weight': torch.zeros(1)}, {}, 0.01)

        with (
            patch('src.resolution_pilots.torch.cuda.is_available', return_value = True),
            patch('src.resolution_pilots.torch.cuda.get_device_name') as gpu_name,
            patch('src.resolution_pilots._train_pilot', return_value = trained) as trainer,
        ):
            # Explicit CPU must still be rejected when an official CUDA run is required
            with self.assertRaisesRegex(RuntimeError, 'MSI CUDA environment'):
                run_resolution_pilots(
                    self.rows, self.images, self.root / 'official_cpu',
                    {'source_sha256': {'fixture': '1'}}, device = 'cpu',
                )

            results, _ = run_resolution_pilots(
                self.rows, self.images, self.root / 'explicit_cpu',
                {'source_sha256': {'fixture': '1'}},
                require_cuda = False, epochs = 1, batch_size = 4, device = 'cpu',
            )

        self.assertEqual(trainer.call_count, 2)
        self.assertTrue(all(call.args[3] == torch.device('cpu')
                            for call in trainer.call_args_list))
        self.assertTrue(all(row['device_type'] == 'cpu' for row in results))
        gpu_name.assert_not_called()

    def test_brief_update_preserves_budgets_and_is_idempotent(self):
        path = self.root / 'BRIEF.md'
        path.write_text('Fixed budget: 25ms, 50ms, 50MB, 70% recall.\n')
        prepared = export_prepared(self.rows, self.root / 'prepared', self.metadata())
        audit = {'reviewed_pairs': 0, 'candidate_pairs': 0}
        rows = self.pilot_fixture()
        record_preparation_in_brief(path, prepared, rows, audit)
        first = path.read_text()
        record_preparation_in_brief(path, prepared, rows, audit)
        self.assertEqual(path.read_text(), first)
        self.assertTrue(first.startswith('Fixed budget: 25ms, 50ms, 50MB, 70% recall.'))


if __name__ == '__main__':
    unittest.main()
