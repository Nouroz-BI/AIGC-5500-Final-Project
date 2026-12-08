'''
Shared from-scratch architecture used by resolution pilots and Section 1.

No pretrained weights are used. Global pooling supports both pilot resolutions
without changing parameter counts or architecture between the two conditions.
'''

# Import required libraries and shared class order
from torch import nn

from src.config import CLASS_NAMES


class ScratchCNN(nn.Module):
    '''Three convolutional stages followed by global pooling and nine logits.'''

    def __init__(self, num_classes = len(CLASS_NAMES), dropout = 0.2):
        super().__init__()
        stages = []
        incoming = 3

        # Preserve the agreed channel sizes and normalization in every condition
        for outgoing in (32, 64, 128):
            stages.extend([
                nn.Conv2d(incoming, outgoing, kernel_size = 3, padding = 1),
                nn.BatchNorm2d(outgoing),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size = 2),
            ])
            incoming = outgoing

        self.features = nn.Sequential(*stages)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p = dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs))
