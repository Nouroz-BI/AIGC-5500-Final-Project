'''
ResNet-18 adaptation conditions for notebook 02.

Four conditions share one architecture and nine-logit head:

- head_only: pretrained backbone frozen; only the new linear head is trained.
- low_rank_adapters: pretrained backbone frozen; trainable low-rank updates are
  added to every 3 x 3 convolution inside the four residual stages, plus the head.
- full_depth_dependent: every weight is trained; learning rates shrink with depth.
- random_init_control: same network and training recipe without pretrained weights.

The frozen team data uses RealWaste training mean/std. Pretrained weights expect
ImageNet statistics, so a fixed input layer converts one to the other inside the
model. The images are not resized and no second image transform is applied.
'''

# Import required libraries
import copy

import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

from src.config import CLASS_NAMES


CONDITIONS = (
    'head_only',
    'low_rank_adapters',
    'full_depth_dependent',
    'random_init_control',
)

PRETRAINED_CONDITIONS = CONDITIONS[:3]

# Published torchvision ImageNet statistics used to train IMAGENET1K_V1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Residual stages from the input toward the classifier; the stem is the shallowest
DEPTH_ORDER = ('stem', 'layer1', 'layer2', 'layer3', 'layer4', 'head')


def load_imagenet_state():
    '''Download/load the official IMAGENET1K_V1 weights as a plain state dictionary.'''

    return ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress = True, check_hash = True)


class InputRenormalizer(nn.Module):
    '''Convert team-normalized inputs to ImageNet-normalized inputs with fixed buffers.'''

    def __init__(self, team_mean, team_std):
        super().__init__()
        team_mean = torch.tensor(team_mean, dtype = torch.float32)
        team_std = torch.tensor(team_std, dtype = torch.float32)
        imagenet_mean = torch.tensor(IMAGENET_MEAN, dtype = torch.float32)
        imagenet_std = torch.tensor(IMAGENET_STD, dtype = torch.float32)

        # x_team = (pixel - team_mean) / team_std; x_imagenet = (pixel - im_mean) / im_std
        self.register_buffer('scale', (team_std / imagenet_std)[None, :, None, None])
        self.register_buffer(
            'shift', ((team_mean - imagenet_mean) / imagenet_std)[None, :, None, None],
        )

    def forward(self, inputs):
        return inputs * self.scale + self.shift


class LowRankConv2d(nn.Module):
    '''Frozen convolution plus a trainable rank-r update: W + (alpha / r) * B(A(x)).'''

    def __init__(self, base, rank, alpha):
        super().__init__()
        if base.groups != 1 or base.bias is not None or rank < 1:
            raise ValueError('Adapters support ungrouped, bias-free convolutions and rank >= 1.')
        self.base = base
        self.rank = rank
        self.scale = alpha / rank

        # A reads the same receptive field as the base layer; B maps rank to outputs
        self.down = nn.Conv2d(
            base.in_channels, rank, base.kernel_size, stride = base.stride,
            padding = base.padding, dilation = base.dilation, bias = False,
        )
        self.up = nn.Conv2d(rank, base.out_channels, kernel_size = 1, bias = False)

        # Zero B so the adapted network starts exactly equal to the pretrained one
        nn.init.kaiming_uniform_(self.down.weight, a = 5 ** 0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        return self.base(inputs) + self.scale * self.up(self.down(inputs))

    def merged_weight(self):
        '''Return the equivalent single-convolution weight for deployment.'''

        delta = torch.einsum('or,rikl->oikl', self.up.weight[:, :, 0, 0], self.down.weight)
        return self.base.weight + self.scale * delta


class AdaptedResNet18(nn.Module):
    '''Nine-class ResNet-18 configured for one adaptation condition.'''

    def __init__(self, condition, normalization, pretrained_state = None,
                 rank = 8, alpha = 16, num_classes = len(CLASS_NAMES), for_loading = False):
        super().__init__()
        if condition not in CONDITIONS:
            raise ValueError(f'Unknown adaptation condition: {condition}')

        pretrained = condition in PRETRAINED_CONDITIONS
        if pretrained and pretrained_state is None and not for_loading:
            raise ValueError('Pretrained conditions need the official ImageNet state.')
        if not pretrained and pretrained_state is not None:
            raise ValueError('The random-initialization control must not receive weights.')

        self.condition = condition
        self.rank = rank
        self.alpha = alpha
        self.renormalize = InputRenormalizer(normalization['mean'], normalization['std'])
        self.backbone = resnet18(weights = None)

        # Load every ImageNet tensor, then replace the 1000-class head with nine logits
        if pretrained and pretrained_state is not None:
            self.backbone.load_state_dict(pretrained_state, strict = True)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

        # Pretrained batch statistics stay fixed when the backbone is frozen
        self.frozen_batchnorm = condition in ('head_only', 'low_rank_adapters')

        if condition == 'head_only':
            self._freeze_backbone()
        elif condition == 'low_rank_adapters':
            self._freeze_backbone()
            self._add_adapters()

    def _freeze_backbone(self):
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad = name.startswith('fc.')

    def _add_adapters(self):
        # Adapt only 3 x 3 convolutions inside residual blocks; the stem and shortcuts stay frozen
        for stage in ('layer1', 'layer2', 'layer3', 'layer4'):
            for block in getattr(self.backbone, stage):
                block.conv1 = LowRankConv2d(block.conv1, self.rank, self.alpha)
                block.conv2 = LowRankConv2d(block.conv2, self.rank, self.alpha)

    def train(self, mode = True):
        '''Keep frozen-backbone BatchNorm layers in evaluation mode during training.'''

        super().train(mode)
        if mode and self.frozen_batchnorm:
            for module in self.backbone.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, inputs):
        return self.backbone(self.renormalize(inputs))


def build_adapted_model(condition, normalization, pretrained_state = None, rank = 8, alpha = 16,
                        for_loading = False):
    '''
    Return fresh weights; call configure_seed before invoking this factory.

    for_loading = True builds the architecture with random weights and no download,
    solely so a saved state dictionary can replace every tensor with strict loading.
    '''

    return AdaptedResNet18(condition, normalization, pretrained_state, rank, alpha,
                           for_loading = for_loading)


def depth_group(parameter_name):
    '''Map a model parameter name to its depth group.'''

    name = parameter_name.removeprefix('backbone.')
    if name.startswith('fc.'):
        return 'head'
    for stage in ('layer1', 'layer2', 'layer3', 'layer4'):
        if name.startswith(stage + '.'):
            return stage
    if name.startswith(('conv1.', 'bn1.')):
        return 'stem'
    raise ValueError(f'Unmapped parameter: {parameter_name}')


def parameter_groups(model, depth_decay = 0.5):
    '''
    Build optimizer groups as (name, parameters, learning-rate multiplier).

    Only full_depth_dependent uses different multipliers: head 1, layer4 decay,
    layer3 decay^2 and so on to the stem at decay^5. All other conditions use
    one multiplier of 1 so the declared learning rate applies directly.
    '''

    if not 0 < depth_decay <= 1:
        raise ValueError('Depth decay must be in (0, 1].')

    grouped = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        key = depth_group(name) if model.condition == 'full_depth_dependent' else 'all_trainable'
        grouped.setdefault(key, []).append(parameter)

    groups = []
    for key, parameters in grouped.items():
        if key == 'all_trainable':
            multiplier = 1.0
        else:
            multiplier = depth_decay ** (len(DEPTH_ORDER) - 1 - DEPTH_ORDER.index(key))
        groups.append({'name': key, 'params': parameters, 'lr_multiplier': multiplier})

    if not groups:
        raise ValueError('The model has no trainable parameters.')
    return groups


def parameter_summary(model):
    '''Count total and trainable parameters, separately for adapters and groups.'''

    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    adapter = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if '.down.' in name or '.up.' in name
    )
    return {
        'total_parameters': total,
        'trainable_parameters': trainable,
        'trainable_fraction': trainable / total,
        'adapter_parameters': adapter,
    }


def frozen_state(model):
    '''Return tensors that must not change: frozen weights and frozen BatchNorm buffers.'''

    state = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters() if not parameter.requires_grad
    }
    if model.frozen_batchnorm:
        for name, buffer in model.named_buffers():
            if name.startswith('backbone.'):
                state[name] = buffer.detach().cpu().clone()
    return state


def check_condition(model):
    '''Raise unless the trainable set matches the declared condition exactly.'''

    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    condition = model.condition

    if condition == 'head_only':
        expected = {name for name, _ in model.named_parameters() if name.startswith('backbone.fc.')}
    elif condition == 'low_rank_adapters':
        expected = {
            name for name, _ in model.named_parameters()
            if name.startswith('backbone.fc.') or '.down.' in name or '.up.' in name
        }
    else:
        expected = {name for name, _ in model.named_parameters()}

    if trainable != expected:
        raise ValueError(f'Trainable parameters do not match condition {condition}.')
    if condition in ('head_only', 'low_rank_adapters') and not model.frozen_batchnorm:
        raise ValueError('Frozen-backbone conditions must keep BatchNorm statistics fixed.')
    return True


def merge_low_rank_adapters(model):
    '''Return a copy whose adapters are folded into plain convolutions for deployment.'''

    merged = copy.deepcopy(model).cpu().eval()
    for module in list(merged.backbone.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LowRankConv2d):
                plain = copy.deepcopy(child.base)
                with torch.no_grad():
                    plain.weight.copy_(child.merged_weight())
                setattr(module, child_name, plain)
    return merged
