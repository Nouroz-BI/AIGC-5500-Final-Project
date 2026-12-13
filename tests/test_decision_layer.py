'''Regression checks for the corrected policy protocol.'''

import unittest
import numpy as np
import pandas as pd

from src.decision_layer import (
    TEXTILE, reward, outcomes, fit_router, tune_threshold, compare, policy_network,
)


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            'label': [TEXTILE, 0, 1], 'confidence': [0.4, 0.6, 0.9], 'split': 'val',
            'cheap': [1, 0, 1], 'expensive': [TEXTILE, 1, 1], 'low_contrast': [True, False, True],
        })

    def test_reward_and_charges(self):
        np.testing.assert_allclose(
            reward(np.array([TEXTILE, 0, 1, TEXTILE]), np.array([2, 0, 0, -1]), 50),
            [-4.1, 0.9, -2.1, -0.35],
        )
        np.testing.assert_equal(outcomes(self.frame, [5, 12], True)[2], [5, 17, 5])
        np.testing.assert_equal(outcomes(self.frame, [5, 12], False)[2], [5, 12, 0])

    def test_split_roles(self):
        with self.assertRaises(ValueError):
            fit_router(self.frame, [5, 12], 0)
        with self.assertRaises(ValueError):
            tune_threshold({0: self.frame}, {0: [5, 12]})
        with self.assertRaises(ValueError):
            compare(self.frame.assign(split = 'holdout'), [5, 12], policy_network(), 0.5, 0)

    def test_review_and_oracle(self):
        metrics, audits, decisions = compare(self.frame, [5, 12], policy_network(), 0.5, 0)
        by_name = metrics.set_index('policy')
        review = by_name.loc['always_review']
        self.assertEqual(review.coverage, 0)
        self.assertEqual(review.recall, 0)
        self.assertTrue(review.excess_review)
        self.assertEqual(len(audits), 162)
        self.assertEqual(len(decisions), 18)
        self.assertEqual(by_name.loc['oracle', 'mean_reward'], metrics.mean_reward.max())


class TimingTests(unittest.TestCase):
    def test_actual_model_calls(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from PIL import Image
        import torch
        from src.decision_timing import decide

        image = Image.new('RGB', (80, 80))
        dataset = SimpleNamespace(image_size = 64, mean = 0, std = 1)
        small = Mock(return_value = torch.tensor([[1.0, 1.1]]))
        large = Mock(return_value = torch.tensor([[2.0, 0.1]]))
        router = Mock(return_value = torch.tensor([[0.0, 0.0, 1.0]]))
        args = (image, dataset, small, large, router, 0.9)
        self.assertEqual(decide(*args, 'always_review'), (2, -1))
        self.assertEqual(decide(*args, 'gradient'), (2, -1))
        self.assertEqual(small.call_count, 1)
        large.assert_not_called()
        self.assertEqual(decide(*args, 'confidence'), (1, 0))
        self.assertEqual(small.call_count, 2)
        self.assertEqual(large.call_count, 1)
