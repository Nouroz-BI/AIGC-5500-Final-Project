'''Shared protocol for the approved RealWaste project. No test-based choices.'''
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 2026
TRAINING_SEEDS = (0, 1, 2)
CLASS_NAMES = (
    'Cardboard', 'Food Organics', 'Glass', 'Metal', 'Miscellaneous Trash',
    'Paper', 'Plastic', 'Textile Trash', 'Vegetation',
)
RARE_CLASS = 'Textile Trash'
RARE_TRAIN_CAP = 120
PLANNED_SPLIT_SIZES = {'train': 2778, 'holdout': 473, 'val': 710, 'test': 721}
# Record the validation pilot evidence before assigning 64 or 128 here.
IMAGE_SIZE = None
FIXED_BUDGET = {
    'median_ms': 25.0, 'p95_ms': 50.0, 'serialized_mb': 50.0,
    'rare_recall': 0.70, 'cpu_threads': 1, 'batch_size': 1,
}
BENCHMARK_HARDWARE = 'Intel Core Ultra 7 155U; 32 GB RAM; Windows 11 Pro'
ROUTER_REWARD = {
    'correct': 1.0, 'wrong': -2.0, 'missed_textile': -4.0,
    'review': -0.25, 'latency_coefficient': 0.1, 'latency_scale_ms': 50.0,
}
# A missed-textile penalty replaces the ordinary error penalty; it is not added.
# Review receives the review penalty; deferred textiles still fail the recall budget.
# Pilot/training settings remain proposals until the common protocol is frozen.
