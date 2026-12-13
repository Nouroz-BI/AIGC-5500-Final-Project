'''Check the shared component setup and execute the four training and routing setups on constructed data.'''

# Import required libraries
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

# Import shared project modules
from src.config import CLASS_NAMES
from src.data import audit_images, assign_splits, add_contrast_groups
from src.experiment_data import (
    configure_seed, load_experiment_data, make_loaders, validate_shared_data,
)
from src.image_data import fit_normalization
from src.preparation import export_prepared, object_sha256


class ExperimentDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.image_root = self.root / 'data' / 'raw' / 'realwaste-main' / 'RealWaste'
        self.prepared_dir = self.root / 'data' / 'processed' / 'realwaste'
        self.project = Path(__file__).resolve().parents[1]
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

        # Unique original pixels support every material in every development split
        for label, class_name in enumerate(CLASS_NAMES):
            folder = self.image_root / class_name
            folder.mkdir(parents = True)

            for index in range(20):
                pixels = np.random.RandomState(label * 100 + index).randint(
                    0, 256, (12, 12, 3), dtype = np.uint8,
                )
                Image.fromarray(pixels).save(folder / f'{index:02}.png')

        rows = add_contrast_groups(assign_splits(audit_images(self.image_root, 64)))
        metadata = {
            'image_size': 64,
            'normalization': fit_normalization(rows, self.image_root, 64),
            'config_sha256': object_sha256({'fixture': 'constructed-data-only'}),
            'source': {'archive_sha256': 'constructed-data-only'},
            'resolution_decision': {
                'selected_size': 64, 'evidence_path': 'constructed-data-only.json',
            },
            'duplicate_audit': {
                'policy': 'exact_pixels_and_confirmed_visual_v1',
                'policy_applied': True, 'exhaustive_visual_review': False,
                'reviewed_pairs': 0, 'candidate_pairs': 0,
            },
        }
        self.prepared = export_prepared(rows, self.prepared_dir, metadata)
        self.manifest_hash = self.prepared.metadata['manifest_file_sha256']

    def tearDown(self):
        torch.set_num_threads(self.old_threads)
        self.temporary.cleanup()

    def load_fixture(self):
        # Only tests substitute the constructed manifest for the real team's pinned hash
        with self.fixture_identity():
            return load_experiment_data(self.prepared_dir, self.image_root)

    def fixture_identity(self):
        return patch.multiple(
            'src.experiment_data',
            TEAM_MANIFEST_SHA256 = self.manifest_hash,
            TEAM_NORMALIZATION_SHA256 = object_sha256(self.prepared.metadata['normalization']),
            TEAM_ARCHIVE_SHA256 = 'constructed-data-only',
        )

    def test_different_valid_freeze_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'different data freeze'):
            load_experiment_data(self.prepared_dir, self.image_root)

    def test_missing_handoff_and_missing_image_have_clear_errors(self):
        with self.assertRaisesRegex(FileNotFoundError, 'distributed outside Git'):
            load_experiment_data(self.root / 'missing', self.image_root)

        image_id = self.prepared.split('train').iloc[-1]['image_id']
        (self.image_root / image_id).unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'development image files are missing'):
            self.load_fixture()

    def test_ready_inputs_preserve_metadata_and_hide_test(self):
        prepared, datasets = self.load_fixture()
        self.assertEqual(set(datasets), {'train', 'holdout', 'val'})
        self.assertEqual(prepared.metadata, self.prepared.metadata)
        checks = validate_shared_data(prepared, datasets)
        self.assertEqual(checks['sampled_images'].tolist(), [9, 9, 9])
        self.assertTrue(checks['raw_hashes_match'].all())
        self.assertTrue(checks['finite_tensors'].all())
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            prepared.split('test')

    def test_modified_sample_pixels_are_rejected(self):
        prepared, datasets = self.load_fixture()
        image_id = prepared.split('train').iloc[0]['image_id']
        Image.fromarray(np.zeros((12, 12, 3), dtype = np.uint8)).save(
            self.image_root / image_id,
        )
        with self.assertRaisesRegex(ValueError, 'Raw image pixels differ'):
            validate_shared_data(prepared, datasets)

    def test_changed_normalization_cannot_reuse_the_same_manifest(self):
        path = self.prepared_dir / 'metadata.json'
        changed = json.loads(path.read_text(encoding = 'utf-8'))
        changed['normalization']['mean'][0] += 0.01
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, 'Normalization differs'):
            self.load_fixture()

    def test_loader_order_is_repeatable_and_evaluation_is_stable(self):
        prepared, datasets = self.load_fixture()
        first = make_loaders(datasets, seed = 0, batch_size = 8)
        again = make_loaders(datasets, seed = 0, batch_size = 8)
        other = make_loaders(datasets, seed = 1, batch_size = 8)
        self.assertEqual(next(iter(first['train']))[2], next(iter(again['train']))[2])
        reference = next(iter(make_loaders(datasets, seed = 0, batch_size = 8)['train']))[2]
        self.assertNotEqual(reference, next(iter(other['train']))[2])

        for split in ('holdout', 'val'):
            identities = [image_id for _, _, batch_ids in first[split] for image_id in batch_ids]
            self.assertEqual(identities, prepared.split(split)['image_id'].tolist())

        self.assertEqual(
            sum(len(labels) for _, labels, _ in first['train']), len(prepared.split('train')),
        )

    def test_seed_reset_is_repeatable_and_invalid_seed_is_rejected(self):
        configure_seed(0)
        first = torch.rand(4)
        configure_seed(0)
        self.assertTrue(torch.equal(first, torch.rand(4)))
        with self.assertRaisesRegex(ValueError, 'agreed training seeds'):
            configure_seed(2026)

    def test_training_and_routing_notebooks_share_setup(self):
        # Shared tags keep future owner training cells outside the smoke-test execution
        shutil.copytree(
            self.project / 'src', self.root / 'src',
            ignore = shutil.ignore_patterns('__pycache__'),
        )
        old_cwd = Path.cwd()
        old_path = list(sys.path)
        snapshots = []
        try:
            os.chdir(self.root)
            with (
                self.fixture_identity(),
                patch('src.experiment_data.torch.cuda.is_available', return_value = False),
                redirect_stdout(io.StringIO()),
            ):
                # Notebooks 05 and 06 read frozen evidence. Their tests run every code cell.
                paths = sorted((self.project / 'notebooks').glob('0[1-4]_*.ipynb'))
                self.assertEqual([path.name[:2] for path in paths], ['01', '02', '03', '04'])
                for path in paths:
                    notebook = json.loads(path.read_text(encoding = 'utf-8'))
                    namespace = {'__name__': '__main__'}
                    for index, cell in enumerate(notebook['cells']):
                        if (
                            cell['cell_type'] == 'code'
                            and 'shared_setup' in cell['metadata'].get('tags', [])
                        ):
                            exec(compile(''.join(cell['source']), f'{path.name}:{index}', 'exec'),
                                 namespace)

                    self.assertNotIn('test', namespace['prepared'].splits)
                    self.assertEqual(namespace['SEEDS'], (0, 1, 2))
                    report = json.loads(namespace['readiness_path'].read_text())
                    self.assertEqual(
                        report['status'], 'shared_data_checked_method_experiments_pending',
                    )
                    snapshots.append({
                        'manifest': namespace['MANIFEST_SHA256'],
                        'normalization': namespace['NORMALIZATION'],
                        'checks': namespace['input_checks'].to_dict(orient = 'records'),
                    })
        finally:
            os.chdir(old_cwd)
            sys.path[:] = old_path

        self.assertEqual(len(snapshots), 4)
        self.assertTrue(all(snapshot == snapshots[0] for snapshot in snapshots))


if __name__ == '__main__':
    unittest.main()
