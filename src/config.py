'''
Shared protocol for the approved RealWaste project.

Keep split identities, class order and fixed budgets consistent across all
notebooks. Record validation evidence before selecting the image resolution.
'''

# Import required libraries
from pathlib import Path


# Locate the repository independently of the notebook's working directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Separate the fixed data-partition seed from the experiment training seeds
SPLIT_SEED = 2026
TRAINING_SEEDS = (0, 1, 2)

# Preserve this class order in labels, model outputs and exported predictions
CLASS_NAMES = (
    'Cardboard',
    'Food Organics',
    'Glass',
    'Metal',
    'Miscellaneous Trash',
    'Paper',
    'Plastic',
    'Textile Trash',
    'Vegetation',
)

# Introduce textile scarcity in training without reallocating evaluation images
RARE_CLASS = 'Textile Trash'
RARE_TRAIN_CAP = 120

# Treat these counts as audit targets; investigate differences before freezing
PLANNED_SPLIT_SIZES = {
    'train': 2778,
    'holdout': 473,
    'val': 710,
    'test': 721,
}

# Legacy provisional default; the selected size is stored in frozen metadata
IMAGE_SIZE = None

# Evaluate every candidate against the approved, unchanged deployment budgets
FIXED_BUDGET = {
    'median_ms': 25.0,
    'p95_ms': 50.0,
    'serialized_mb': 50.0,
    'rare_recall': 0.70,
    'cpu_threads': 1,
    'batch_size': 1,
}

# Use this reference machine for official CPU inference measurements
BENCHMARK_HARDWARE = 'Intel Core Ultra 7 155U; 32 GB RAM; Windows 11 Pro'

# Freeze rewards before policy training; the missed-textile penalty replaces
# the ordinary error penalty. Deferred textiles still fail the recall budget.
ROUTER_REWARD = {
    'correct': 1.0,
    'wrong': -2.0,
    'missed_textile': -4.0,
    'review': -0.25,
    'latency_coefficient': 0.1,
    'latency_scale_ms': 50.0,
}

# Pilot and training settings remain proposals until their protocol is frozen
