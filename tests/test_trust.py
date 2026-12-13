'''Regression checks for the validation-only trust study.'''

import unittest

import numpy as np
import pandas as pd
import torch

from src.artifacts import state_sha256
from src.config import CLASS_NAMES
from src.models import ScratchCNN
from src.trust import (
    TEXTILE, _audit, decisions, fit_temperature, negative_log_likelihood,
    probabilities, reliability_bins, seed_summary,
)
from src.trust_images import budget_table, corrupt, explanation_check
from src.trust_inputs import aligned_logits


class TrustTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            'image_id': ['a', 'b', 'c'], 'label': [0, TEXTILE, 0],
            'low_contrast': [True, False, False], 'split': 'holdout',
        })
        self.logits = np.zeros((3, len(CLASS_NAMES)))
        self.logits[:, 0] = 6

    def test_temperature_uses_holdout_and_preserves_argmax(self):
        temperature = fit_temperature(self.logits, self.frame)
        labels = self.frame.label.to_numpy()
        self.assertLess(negative_log_likelihood(self.logits, labels, temperature),
                        negative_log_likelihood(self.logits, labels, 1.0))
        scaled = probabilities(self.logits, temperature)
        np.testing.assert_array_equal(scaled.argmax(1), self.logits.argmax(1))
        self.assertEqual(sum(item['count'] for item in reliability_bins(scaled, labels)), 3)
        for split in ['train', 'val', 'test']:
            with self.assertRaises(ValueError):
                fit_temperature(self.logits, self.frame.assign(split = split))

    def test_alignment_requires_complete_unique_ids(self):
        self.logits[1, TEXTILE] = 8
        table = self.frame.rename(columns = {'label': 'y_true'}).assign(
            seed = 0, model_id = 'cnn', y_pred = self.logits.argmax(1),
        )
        for index in range(len(CLASS_NAMES)):
            table[f'logits_{index}'] = self.logits[:, index]
        recovered = aligned_logits(table.iloc[::-1], self.frame, 'holdout', 'cnn', 0)
        np.testing.assert_array_equal(recovered, self.logits)
        for bad in [table.iloc[:-1], table.iloc[[0, 1, 1]], table.assign(y_true = 0)]:
            with self.assertRaises(ValueError):
                aligned_logits(bad, self.frame, 'holdout', 'cnn', 0)

    def test_textile_rule_uses_calibrated_scores_without_changing_logits(self):
        self.logits[0, TEXTILE] = 5.2
        original = self.logits.copy()
        self.assertEqual(decisions(self.logits, 1.0, True)[0], 0)
        self.assertEqual(decisions(self.logits, 2.0, True)[0], TEXTILE)
        np.testing.assert_array_equal(self.logits, original)

    def test_slice_denominators_and_undefined_recall(self):
        metrics, rows = _audit(self.frame, np.array([TEXTILE, TEXTILE, 0]), {})
        self.assertEqual(metrics['textile_fpr'], 0.5)
        low = next(row for row in rows if row['slice'] == 'low_contrast'
                   and row['class_id'] == TEXTILE)
        self.assertIsNone(low['recall'])
        self.assertEqual(low['false_positive_rate'], 1.0)

    def test_no_seed_pooling(self):
        table = pd.DataFrame({'method': 'cnn', 'seed': [0, 1, 2], 'value': [1, 2, 3]})
        summary = seed_summary(table, ['method'], ['value'])
        self.assertEqual(summary.value_std.iloc[0], 1.0)
        with self.assertRaises(ValueError):
            seed_summary(table.iloc[[0, 0, 2]], ['method'], ['value'])

    def test_corruptions_are_bounded_and_repeatable(self):
        image = torch.linspace(0, 1, 3 * 16 * 16).reshape(1, 3, 16, 16)
        for name in ('dim', 'blur', 'noise'):
            shifted = corrupt(image, name)
            self.assertTrue(torch.equal(shifted, corrupt(image, name)))
            self.assertFalse(torch.equal(image, shifted))
            self.assertTrue(bool((shifted >= 0).all() and (shifted <= 1).all()))

    def test_randomization_preserves_the_source_model(self):
        model = ScratchCNN().eval()
        digest = state_sha256(model.state_dict())
        trained, control, scores = explanation_check(
            model, torch.rand(2, 3, 16, 16), torch.tensor([0, 1]), 0,
        )
        self.assertFalse(np.array_equal(trained, control))
        self.assertEqual(len(scores), 2)
        self.assertEqual(digest, state_sha256(model.state_dict()))

    def test_benchmark_requires_reference_hardware_and_all_limits(self):
        keys = {'method': ['cnn'] * 3, 'seed': [0, 1, 2]}
        metrics = pd.DataFrame({
            **keys, 'condition': 'clean', 'policy': 'weighted', 'macro_f1': 0.8,
            'textile_recall': [0.70, 0.70, 0.69],
        })
        sizes = pd.DataFrame({**keys, 'state_mb': 50.0})
        timings = pd.DataFrame({
            **keys, 'policy': 'weighted', 'median_ms': 25.0, 'p95_ms': 50.0,
            'reference_machine': [False, True, True],
        })
        self.assertEqual(budget_table(metrics, sizes, timings).eligible.tolist(), [False, True, False])


if __name__ == '__main__':
    unittest.main()
