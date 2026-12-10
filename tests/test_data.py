'''Check the approved counts, exclusions, identity and label-free groups.'''
import unittest
from collections import Counter
from src.data import assign_splits, add_contrast_groups, manifest_sha256
from src.config import PLANNED_SPLIT_SIZES


def inventory():
    counts = [461, 411, 420, 790, 495, 500, 921, 318, 436]
    return [{'image_id': f'{c}/{i:04}', 'label': c, 'pixel_sha256': f'{c}:{i}', 'contrast': i % 11}
            for c, n in enumerate(counts) for i in range(n)]


class DataTests(unittest.TestCase):
    def test_approved_counts_and_cap(self):
        rows = assign_splits(inventory())
        counts = Counter(r['split'] for r in rows)
        for split, expected in PLANNED_SPLIT_SIZES.items():
            self.assertEqual(counts[split], expected)
        self.assertEqual(counts['excluded'], 70)
        self.assertEqual(sum(r['is_rare'] and r['split'] == 'train' for r in rows), 120)
        self.assertEqual(sum(r['is_rare'] and r['split'] == 'val' for r in rows), 47)
        self.assertEqual(sum(r['is_rare'] and r['split'] == 'test' for r in rows), 50)

    def test_order_independence(self):
        self.assertEqual(assign_splits(inventory()), assign_splits(inventory()[::-1]))

    def test_cap_preserves_evaluation_ids(self):
        a, b = assign_splits(inventory(), rare_train_cap=120), assign_splits(inventory(), rare_train_cap=190)
        for split in ('holdout', 'val', 'test'):
            self.assertEqual([r['image_id'] for r in a if r['split'] == split],
                             [r['image_id'] for r in b if r['split'] == split])

    def test_low_contrast_count_and_tie_break(self):
        rows = add_contrast_groups(assign_splits(inventory()))
        self.assertEqual(sum(r['split'] == 'val' and r['low_contrast'] for r in rows), 142)
        self.assertEqual(manifest_sha256(rows), manifest_sha256(rows[::-1]))

    def test_duplicate_pixels_stop_preparation(self):
        rows = inventory(); rows[1]['pixel_sha256'] = rows[0]['pixel_sha256']
        with self.assertRaises(ValueError):
            assign_splits(rows)


if __name__ == '__main__':
    unittest.main()
