'''Shared classification and slice audit metrics, including abstentions and uncertainty.'''
from math import sqrt
from statistics import NormalDist


def wilson_interval(successes, total, confidence=0.95):
    '''Binomial interval for one model on one split; do not pool repeated-seed examples.'''
    if total < 0 or successes < 0 or successes > total or not 0 < confidence < 1:
        raise ValueError('Invalid binomial counts or confidence.')
    if total == 0:
        return None, None
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half_width = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def classification_report(y_true, y_pred, class_names, low_contrast=None):
    '''Return overall metrics and per-class audits for all/low/other contrast.

    Predictions -1 mean human review and count as incorrect automatic decisions.
    Textile FPR uses the all-slice Textile Trash row: negatives are non-textiles.
    Low-contrast recall/FPR is reported one-vs-rest for EACH material within that
    slice. Membership itself is not a predicted target. Empty denominators are
    None (export as null), never misleading zeros. No calibration is fitted here.
    '''
    truth, pred = list(y_true), list(y_pred)
    count = len(class_names)
    if count < 2 or len(set(class_names)) != count:
        raise ValueError('Provide unique names for at least two classes.')
    if not truth or len(truth) != len(pred):
        raise ValueError('Aligned, nonempty predictions and labels are required.')
    if any(v not in range(count) for v in truth):
        raise ValueError('True labels must be integer class IDs.')
    if any(v not in range(-1, count) for v in pred):
        raise ValueError('Predictions must be class IDs or -1 for review.')
    masks = {'all': [True] * len(truth)}
    if low_contrast is not None:
        mask = list(low_contrast)
        if len(mask) != len(truth) or any(v not in (True, False) for v in mask):
            raise ValueError('The contrast mask must align with predictions.')
        masks.update(low_contrast=mask, other_contrast=[not v for v in mask])
    rows = []
    for slice_name, mask in masks.items():
        pairs = [(a, b) for a, b, keep in zip(truth, pred, mask) if keep]
        for class_id, class_name in enumerate(class_names):
            tp = sum(a == class_id and b == class_id for a, b in pairs)
            fn = sum(a == class_id and b != class_id for a, b in pairs)
            fp = sum(a != class_id and b == class_id for a, b in pairs)
            tn = sum(a != class_id and b != class_id for a, b in pairs)
            lo, hi = wilson_interval(tp, tp + fn)
            rows.append({
                'slice': slice_name, 'class_id': class_id, 'class_name': class_name,
                'n': len(pairs), 'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
                'support': tp + fn, 'negative_support': tn + fp,
                'precision': tp / (tp + fp) if tp + fp else None,
                'recall': tp / (tp + fn) if tp + fn else None,
                'recall_ci95_low': lo, 'recall_ci95_high': hi,
                'false_positive_rate': fp / (tn + fp) if tn + fp else None,
                'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            })
    all_rows = [r for r in rows if r['slice'] == 'all']
    supported_f1 = [r['f1'] for r in all_rows if r['f1'] is not None]
    return {
        'n': len(truth),
        'accuracy': sum(a == b for a, b in zip(truth, pred)) / len(truth),
        'macro_f1': sum(supported_f1) / len(supported_f1) if supported_f1 else None,
        'review_rate': pred.count(-1) / len(pred),
        'audit_rows': rows,
    }
