'''
Shared classification metrics, group audits and recall uncertainty.

Human-review predictions count as missed automatic decisions. Undefined rates
remain None so exported tables can distinguish missing denominators from zeros.
'''

# Import required libraries
from math import sqrt
from statistics import NormalDist


def wilson_interval(successes, total, confidence = 0.95):
    '''
    Return a Wilson binomial confidence interval, or (None, None) if total is zero.

    Use an interval for one model on one split. Predictions from repeated seeds
    on the same images must not be pooled as independent observations.
    '''

    # Reject impossible counts and invalid confidence levels
    if (
        total < 0
        or successes < 0
        or successes > total
        or not 0 < confidence < 1
    ):
        raise ValueError('Invalid binomial counts or confidence.')

    if total == 0:
        return None, None

    # Compute the Wilson center and half-width from the observed success rate
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half_width = (
        z * sqrt(p * (1 - p) / total + z * z / (4 * total * total))
        / denominator
    )

    return max(0.0, center - half_width), min(1.0, center + half_width)


def classification_report(y_true, y_pred, class_names, low_contrast = None):
    '''
    Return overall metrics and per-class audits for each available contrast slice.

    Prediction -1 means human review and counts as an incorrect automatic
    decision. Textile FPR uses non-textiles as negatives. Within contrast slices,
    recall and FPR remain one-versus-rest material metrics, not predictions of
    group membership. Empty denominators produce None; no calibration is fitted.
    '''

    # Materialize inputs once so repeated validation and counting use the same data
    truth, pred = list(y_true), list(y_pred)
    count = len(class_names)

    # Check class identities, label alignment and the review sentinel
    if count < 2 or len(set(class_names)) != count:
        raise ValueError('Provide unique names for at least two classes.')

    if not truth or len(truth) != len(pred):
        raise ValueError('Aligned, nonempty predictions and labels are required.')

    if any(v not in range(count) for v in truth):
        raise ValueError('True labels must be integer class IDs.')

    if any(v not in range(-1, count) for v in pred):
        raise ValueError('Predictions must be class IDs or -1 for review.')

    # Add complementary contrast slices only when aligned membership is supplied
    masks = {'all': [True] * len(truth)}

    if low_contrast is not None:
        mask = list(low_contrast)

        if len(mask) != len(truth) or any(v not in (True, False) for v in mask):
            raise ValueError('The contrast mask must align with predictions.')

        masks.update(
            low_contrast = mask,
            other_contrast = [not v for v in mask],
        )

    # Count each material against all other labels within the current slice
    rows = []

    for slice_name, mask in masks.items():
        pairs = [(a, b) for a, b, keep in zip(truth, pred, mask) if keep]

        for class_id, class_name in enumerate(class_names):
            tp = sum(a == class_id and b == class_id for a, b in pairs)
            fn = sum(a == class_id and b != class_id for a, b in pairs)
            fp = sum(a != class_id and b == class_id for a, b in pairs)
            tn = sum(a != class_id and b != class_id for a, b in pairs)
            lo, hi = wilson_interval(tp, tp + fn)

            # Preserve denominators and recall intervals alongside each rate
            rows.append({
                'slice': slice_name,
                'class_id': class_id,
                'class_name': class_name,
                'n': len(pairs),
                'tp': tp,
                'fn': fn,
                'fp': fp,
                'tn': tn,
                'support': tp + fn,
                'negative_support': tn + fp,
                'precision': tp / (tp + fp) if tp + fp else None,
                'recall': tp / (tp + fn) if tp + fn else None,
                'recall_ci95_low': lo,
                'recall_ci95_high': hi,
                'false_positive_rate': fp / (tn + fp) if tn + fp else None,
                'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            })

    # Compute macro F1 over the defined class F1 values in the complete split
    all_rows = [r for r in rows if r['slice'] == 'all']
    supported_f1 = [r['f1'] for r in all_rows if r['f1'] is not None]

    return {
        'n': len(truth),
        'accuracy': sum(a == b for a, b in zip(truth, pred)) / len(truth),
        'macro_f1': sum(supported_f1) / len(supported_f1) if supported_f1 else None,
        'review_rate': pred.count(-1) / len(pred),
        'audit_rows': rows,
    }
