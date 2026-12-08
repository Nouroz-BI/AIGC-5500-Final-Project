'''Check metric meaning on known predictions, not only agreement with itself.'''
import unittest
from src.evaluation import classification_report, wilson_interval


class EvaluationTests(unittest.TestCase):
    def test_known_binary_case(self):
        r = classification_report([0, 0, 1, 1], [0, 0, 0, 1], ['ham', 'spam'])
        self.assertAlmostEqual(r['accuracy'], 0.75)
        self.assertAlmostEqual(r['macro_f1'], (0.8 + 2 / 3) / 2)
        spam = r['audit_rows'][1]
        self.assertEqual(spam['recall'], 0.5)
        self.assertEqual(spam['false_positive_rate'], 0)

    def test_deferred_positive_is_missed(self):
        r = classification_report([0, 1, 1], [1, -1, 1], ['other', 'textile'])
        textile = r['audit_rows'][1]
        self.assertEqual((textile['tp'], textile['fn'], textile['fp']), (1, 1, 1))
        self.assertEqual(textile['recall'], 0.5)
        self.assertEqual(textile['false_positive_rate'], 1)

    def test_slice_fpr_uses_negatives_inside_slice(self):
        r = classification_report([0, 0, 1, 1], [1, 0, 1, 0], ['a', 'b'], [True, False, True, False])
        b = next(x for x in r['audit_rows'] if x['slice'] == 'low_contrast' and x['class_id'] == 1)
        self.assertEqual(b['n'], 2)
        self.assertEqual(b['false_positive_rate'], 1)
        self.assertEqual(b['recall'], 1)

    def test_no_negatives_means_undefined_fpr(self):
        r = classification_report([1, 1], [1, 1], ['a', 'b'])
        self.assertIsNone(r['audit_rows'][1]['false_positive_rate'])
        self.assertIsNone(r['audit_rows'][0]['recall'])

    def test_wilson_known_boundary(self):
        lo, hi = wilson_interval(0, 10)
        self.assertAlmostEqual(lo, 0)
        self.assertAlmostEqual(hi, 0.2775327999)
        self.assertEqual(wilson_interval(0, 0), (None, None))

    def test_invalid_alignment_fails(self):
        with self.assertRaises(ValueError):
            classification_report([0], [0, 1], ['a', 'b'])


if __name__ == '__main__':
    unittest.main()
