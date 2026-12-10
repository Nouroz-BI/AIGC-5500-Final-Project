'''Verify handoff failure modes on temporary constructed artifacts, not real data.'''
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.config import CLASS_NAMES
from src.prepared_data import load_prepared_data


class PreparedDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.folder = Path(self.temp.name)
        rows = []
        for split in ('train', 'holdout', 'val', 'test'):
            for i in range(10):
                rows.append({'image_id': f'{split}/{i}.jpg', 'label': i % 9,
                             'pixel_sha256': f'{split}{i}', 'split': split,
                             'is_rare': i % 9 == 7, 'low_contrast': i < 2,
                             'contrast_resolution': 64})
        pd.DataFrame(rows).to_csv(self.folder / 'manifest.csv', index=False)
        self.meta = {'schema_version': 1, 'frozen': True, 'image_size': 64,
                     'class_names': list(CLASS_NAMES), 'split_seed': 2026,
                     'duplicate_review_complete': True,
                     'resolution_decision': {'selected_size': 64, 'evidence_path': 'test-fixture-only.csv'},
                     'normalization': {'mean': [0.5] * 3, 'std': [0.2] * 3, 'fitted_on': 'train'},
                     'split_sizes': dict.fromkeys(('train', 'holdout', 'val', 'test'), 10),
                     'manifest_file_sha256': hashlib.sha256((self.folder / 'manifest.csv').read_bytes()).hexdigest()}
        self.write_meta()

    def tearDown(self):
        self.temp.cleanup()

    def write_meta(self):
        (self.folder / 'metadata.json').write_text(json.dumps(self.meta))

    def test_default_excludes_test(self):
        data = load_prepared_data(self.folder)
        self.assertEqual(set(data.splits), {'train', 'holdout', 'val'})
        with self.assertRaises(ValueError):
            data.split('test')
        self.assertEqual(len(load_prepared_data(self.folder, allow_test=True).split('test')), 10)

    def test_returns_independent_split_copy(self):
        data = load_prepared_data(self.folder)
        copy = data.split('train'); copy.loc[0, 'label'] = 8
        self.assertEqual(data.split('train').loc[0, 'label'], 0)

    def test_rejects_modified_manifest(self):
        with (self.folder / 'manifest.csv').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            load_prepared_data(self.folder)

    def test_rejects_unfrozen_or_leaked_statistics(self):
        self.meta['frozen'] = False; self.write_meta()
        with self.assertRaisesRegex(ValueError, 'frozen'):
            load_prepared_data(self.folder)
        self.meta['frozen'] = True; self.meta['normalization']['fitted_on'] = 'val'; self.write_meta()
        with self.assertRaisesRegex(ValueError, 'training only'):
            load_prepared_data(self.folder)

    def test_requires_resolution_evidence(self):
        self.meta['resolution_decision'] = {}; self.write_meta()
        with self.assertRaisesRegex(ValueError, 'pilot evidence'):
            load_prepared_data(self.folder)

    def test_missing_data_has_clear_instruction(self):
        (self.folder / 'metadata.json').unlink()
        with self.assertRaisesRegex(FileNotFoundError, '00_data_preparation'):
            load_prepared_data(self.folder)


if __name__ == '__main__':
    unittest.main()
