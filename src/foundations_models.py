'''Simple baseline and model factories for the foundations comparison.'''

# Import required libraries and the unchanged preparation-pilot CNN
from torch import nn

from src.config import CLASS_NAMES
from src.models import ScratchCNN


class PooledMLP(nn.Module):
    '''Pool RGB to 16 x 16, then use one 128-unit hidden layer and nine logits.'''

    def __init__(self, num_classes = len(CLASS_NAMES)):
        super().__init__()
        self.network = nn.Sequential(
            nn.AdaptiveAvgPool2d((16, 16)),
            nn.Flatten(),
            nn.Linear(3 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, inputs):
        return self.network(inputs)


def build_foundations_model(architecture):
    '''Return fresh weights; call configure_seed before invoking this factory.'''

    if architecture == 'pooled_mlp':
        return PooledMLP()

    if architecture == 'scratch_cnn':
        return ScratchCNN()

    raise ValueError(f'Unknown foundations architecture: {architecture}')
