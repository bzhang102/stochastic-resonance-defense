'''
Classifiers split into an encoder (run under stochastic resonance) and a head
(run once on the aggregated features), for every architecture used in the paper:

    CIFAR ResNet-18 / ResNet-50 (MART/FSR layout), WideResNet-34-10 (TRADES layout),
    torchvision ResNet-50 (ImageNet), timm ViT (ImageNet), timm MLP-Mixer (CIFAR-10).

The split point names the last stage run under SR, e.g. 'layer4' (the bottleneck before
the linear classifier, as in Table 1) or 'layer2' (best ResNet-50 setting, Table 12).
'''
import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.nn.functional as F
from sr.core import StochasticResonance, OutputEnsemble, LatentNoise, make_transforms, translate
from sr.utils import Normalize, IMAGENET_MEAN, IMAGENET_STD, load_checkpoint


class StagedModel(nn.Module):
    '''
    A classifier expressed as a sequence of named stages followed by a final head

    Args:
        stages : list[tuple[str, callable]]
            ordered (name, module) stages
        final : callable
            maps the output of the last stage to logits
        to_features : callable
            converts an intermediate representation into what SR aggregates
            (e.g. ViT tokens -> (patch map, prefix tokens)); identity for CNNs
        from_features : callable
            inverse of to_features
        normalize : nn.Module
            input normalization applied inside the encoder (after the SR transformation)
    '''

    def __init__(self, stages, final, to_features=None, from_features=None, normalize=None):
        super(StagedModel, self).__init__()

        self.stage_names = [name for name, _ in stages]
        self.stages = nn.ModuleList([module for _, module in stages])
        self.final = final
        self.to_features = to_features or (lambda z, x: z)
        self.from_features = from_features or (lambda f: f)
        self.normalize = normalize if normalize is not None else nn.Identity()

    def split_index(self, split):
        if split in [None, 'last']:
            return len(self.stages) - 1
        if isinstance(split, int):
            return split
        if split not in self.stage_names:
            raise ValueError('Unknown split {}, available: {}'.format(split, self.stage_names))
        return self.stage_names.index(split)

    def encode(self, x, split):
        '''
        Runs normalization and stages[0..split]; returns SR-aggregatable features
        '''

        index = self.split_index(split)
        z = self.normalize(x)
        for stage in self.stages[:index + 1]:
            z = stage(z)
        return self.to_features(z, x)

    def decode(self, features, split):
        '''
        Runs stages[split+1..] and the final head
        '''

        index = self.split_index(split)
        z = self.from_features(features)
        for stage in self.stages[index + 1:]:
            z = stage(z)
        return self.final(z)

    def forward(self, x):
        return self.decode(self.encode(x, 'last'), 'last')


'''
Architectures
'''
class _Stem(nn.Module):

    def __init__(self, *modules):
        super(_Stem, self).__init__()
        self.modules_ = nn.ModuleList(modules)

    def forward(self, x):
        for m in self.modules_:
            x = m(x)
        return x


class _Func(nn.Module):

    def __init__(self, func):
        super(_Func, self).__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)


def staged_cifar_resnet(model):
    '''
    MART / FSR / kuangliu CIFAR ResNet: stem, layer1..layer4, then pool + linear
    '''

    stem = _Func(lambda x: F.relu(model.bn1(model.conv1(x))))
    stages = [('stem', stem)] + [('layer{}'.format(i), getattr(model, 'layer{}'.format(i))) for i in range(1, 5)]
    final = _Func(lambda z: model.linear(F.adaptive_avg_pool2d(z, 1).flatten(1)))

    staged = StagedModel(stages, final)
    staged.model = model
    return staged


def staged_wideresnet(model):
    '''
    TRADES WideResNet: stem (conv1), block1, block2, block3 + relu(bn1), then pool + fc
    '''

    # block3 includes the final relu(bn1), so SR at block3 averages the post-activation bottleneck
    block3 = _Func(lambda z: model.relu(model.bn1(model.block3(z))))
    block3.block3, block3.bn1 = model.block3, model.bn1
    stages = [('stem', model.conv1), ('block1', model.block1), ('block2', model.block2), ('block3', block3)]
    final = _Func(lambda z: model.fc(F.adaptive_avg_pool2d(z, 1).flatten(1)))

    staged = StagedModel(stages, final)
    staged.model = model
    return staged


def staged_torchvision_resnet(model, normalize=True):
    '''
    torchvision ImageNet ResNet: stem (conv1, bn1, relu, maxpool = "Initial Conv."), layer1..layer4
    '''

    stem = _Stem(model.conv1, model.bn1, model.relu, model.maxpool)
    stages = [('stem', stem)] + [('layer{}'.format(i), getattr(model, 'layer{}'.format(i))) for i in range(1, 5)]
    final = _Func(lambda z: model.fc(torch.flatten(model.avgpool(z), 1)))

    staged = StagedModel(
        stages, final,
        normalize=Normalize(IMAGENET_MEAN, IMAGENET_STD) if normalize else None)
    staged.model = model
    return staged


def _tokens_to_map(tokens, n_prefix, height, width):
    prefix = tokens[:, :n_prefix]
    patches = tokens[:, n_prefix:]
    n_batch, n_patch, n_channel = patches.shape
    assert n_patch == height * width, 'Token count {} != grid {}x{}'.format(n_patch, height, width)
    feature_map = patches.transpose(1, 2).reshape(n_batch, n_channel, height, width)
    return feature_map, prefix


def _map_to_tokens(feature_map, prefix):
    patches = feature_map.flatten(2).transpose(1, 2)
    return torch.cat([prefix, patches], dim=1) if prefix is not None and prefix.shape[1] > 0 else patches


def staged_timm_vit(model, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    '''
    timm VisionTransformer: embed (patch projection + position embedding = "conv_proj"),
    block_00..block_{L-1}, then final norm + head. SR aggregates the patch-token map
    (reshaped to 2D) and averages prefix (CLS / register) tokens.
    '''

    n_prefix = getattr(model, 'num_prefix_tokens', 1)
    patch_size = model.patch_embed.patch_size

    def embed(x):
        x = model.patch_embed(x)
        x = model._pos_embed(x)
        x = model.patch_drop(x)
        return model.norm_pre(x)

    stages = [('embed', _Func(embed))] + [
        ('block_{:02d}'.format(i), block) for i, block in enumerate(model.blocks)]

    def to_features(tokens, x):
        height, width = x.shape[-2] // patch_size[0], x.shape[-1] // patch_size[1]
        return _tokens_to_map(tokens, n_prefix, height, width)

    def from_features(features):
        feature_map, prefix = features
        return _map_to_tokens(feature_map, prefix)

    final = _Func(lambda z: model.forward_head(model.norm(z)))

    staged = StagedModel(stages, final, to_features, from_features, normalize=Normalize(mean, std))
    staged.model = model
    return staged


def staged_timm_mixer(model, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), head=None):
    '''
    timm MlpMixer: stem (patch embedding), block_00.., then norm + mean pool + head.
    head optionally replaces model.head (e.g. a CIFAR-10 linear probe).
    '''

    patch_size = model.stem.patch_size

    stages = [('embed', model.stem)] + [
        ('block_{:02d}'.format(i), block) for i, block in enumerate(model.blocks)]

    def to_features(tokens, x):
        height, width = x.shape[-2] // patch_size[0], x.shape[-1] // patch_size[1]
        feature_map, _ = _tokens_to_map(tokens, 0, height, width)
        return feature_map

    def from_features(feature_map):
        return feature_map.flatten(2).transpose(1, 2)

    classifier = head if head is not None else model.head
    final = _Func(lambda z: classifier(model.norm(z).mean(dim=1)))

    staged = StagedModel(stages, final, to_features, from_features, normalize=Normalize(mean, std))
    staged.model = model
    staged.classifier = classifier
    return staged


'''
Defended classifier
'''
DEFENSES = ['none', 'sr', 'sr_reference', 'output_ensemble']


def reference_cifar_sr(encoder, x, level, patch_size=8):
    '''
    Port of the CIFAR stochastic resonance used for Table 1 (github.com/bzhang102/sr_robust,
    models/*_nofsr_sr.py), kept bit-for-bit, including:
      - the input is shifted with torchvision affine(translate=[i, j]), i.e. i horizontally and
        j vertically, while the realignment applies i to rows and j to columns
      - the first member (i, j) = (-d, -d) enters with weight 1 and is not realigned
      - members are summed, not averaged
      - realignment weights assume patch_size = 8 pixels per feature cell for every network
    '''

    b = x.shape[0]
    pairs = [(i, j) for i in range(-level, level + 1) for j in range(-level, level + 1)]
    feature_field = encoder(torch.cat([translate(x, i, j) for i, j in pairs], dim=0))

    p, pp = patch_size, patch_size ** 2
    ensembled = feature_field[0:b].clone()
    for k in range(1, len(pairs)):
        i, j = pairs[k]
        h, w = abs(i), abs(j)
        temp = feature_field[k * b:(k + 1) * b]
        ensembled = ensembled + temp * ((p - h) * (p - w) / pp)
        add = torch.zeros_like(ensembled)
        if i > 0:
            add[:, :, :-1, :] += temp[:, :, 1:, :] * (h * (p - w) / pp)
        elif i < 0:
            add[:, :, 1:, :] += temp[:, :, :-1, :] * (h * (p - w) / pp)
        if j > 0:
            add[:, :, :, :-1] += temp[:, :, :, 1:] * ((p - h) * w / pp)
        elif j < 0:
            add[:, :, :, 1:] += temp[:, :, :, :-1] * ((p - h) * w / pp)
        if i > 0 and j > 0:
            add[:, :, :-1, :-1] += temp[:, :, 1:, 1:] * (h * w / pp)
        elif i > 0 and j < 0:
            add[:, :, :-1, 1:] += temp[:, :, 1:, :-1] * (h * w / pp)
        elif i < 0 and j > 0:
            add[:, :, 1:, :-1] += temp[:, :, :-1, 1:] * (h * w / pp)
        elif i < 0 and j < 0:
            add[:, :, 1:, 1:] += temp[:, :, :-1, :-1] * (h * w / pp)
        ensembled = ensembled + add
    return ensembled


class DefendedClassifier(nn.Module):
    '''
    Applies a test-time defense to a StagedModel

    Args:
        staged : StagedModel
            classifier
        defense : str
            none, sr (stochastic resonance), output_ensemble (TTE-style logit averaging)
        level : int
            resonance level d
        split : str or int
            last stage run under SR
        family : str
            translation or rotation
        rotation_step : float
            rotation spacing in degrees
        fill : str
            boundary handling
        aggregation : str
            mean or valid
        chunk_size : int
            transformations per encoder pass
        feature_noise_sigma : float
            if > 0, Gaussian noise (relative to feature std) is injected at the split point
            (feature-space stochastic defense, Appendix L); combinable with SR
    '''

    def __init__(self, staged, defense='sr', level=1, split='last', family='translation',
                 rotation_step=1.0, fill='zero', aggregation='mean', chunk_size=0, align='lattice',
                 feature_noise_sigma=0.0):
        super(DefendedClassifier, self).__init__()
        self.align = align

        assert defense in DEFENSES, 'Invalid defense {}, available: {}'.format(defense, DEFENSES)

        self.staged = staged
        self.defense = defense
        self.level = level
        self.split = split
        self.transforms = make_transforms(level, family=family, rotation_step=rotation_step)
        self.fill = fill
        self.aggregation = aggregation
        self.chunk_size = chunk_size
        self.feature_noise_sigma = feature_noise_sigma

    def encoder(self, x):
        return self.staged.encode(x, self.split)

    def forward(self, x):

        encoder = self.encoder
        if self.feature_noise_sigma > 0:
            encoder = LatentNoise(encoder, sigma=self.feature_noise_sigma)

        if self.defense == 'none' or self.level == 0:
            return self.staged.decode(encoder(x), self.split)

        if self.defense == 'sr_reference':
            return self.staged.decode(reference_cifar_sr(encoder, x, self.level), self.split)

        if self.defense == 'sr':
            sr = StochasticResonance(
                encoder, self.transforms,
                chunk_size=self.chunk_size, fill=self.fill, aggregation=self.aggregation, align=self.align)
            return self.staged.decode(sr(x), self.split)

        if self.defense == 'output_ensemble':
            full = lambda z: self.staged.decode(encoder(z), self.split)
            return OutputEnsemble(full, self.transforms, align_output=False, fill=self.fill)(x)

        raise ValueError(self.defense)


'''
Loading
'''
def load_state_dict(model, path, strict=True):
    '''
    Loads common checkpoint formats ({'state_dict': ...}, {'model': ...}, raw), stripping
    DataParallel 'module.' prefixes
    '''

    checkpoint = load_checkpoint(path)
    if isinstance(checkpoint, dict):
        for key in ['state_dict', 'model_state_dict', 'model', 'net']:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break

    state_dict = {
        (k[len('module.'):] if k.startswith('module.') else k): v
        for k, v in checkpoint.items()
    }

    result = model.load_state_dict(state_dict, strict=strict)
    return result


def build_cifar_model(arch, checkpoint=None, num_classes=10):
    '''
    Builds a staged CIFAR classifier: resnet18, resnet50, wrn34
    '''

    from classification.models.cifar_resnet import ResNet18, ResNet50
    from classification.models.wideresnet import WideResNet34

    if arch == 'resnet18':
        model, builder = ResNet18(num_classes), staged_cifar_resnet
    elif arch == 'resnet50':
        model, builder = ResNet50(num_classes), staged_cifar_resnet
    elif arch == 'wrn34':
        model, builder = WideResNet34(num_classes), staged_wideresnet
    else:
        raise ValueError('Unknown CIFAR architecture: {}'.format(arch))

    if checkpoint:
        load_state_dict(model, checkpoint)

    return builder(model.eval())


def default_split(arch):
    '''
    SR split used in the paper: before the final linear layer for CIFAR models (Table 1),
    Residual Block 2 for ImageNet ResNet-50 (Table 12), all blocks for token models
    '''

    return {
        'resnet18': 'layer4',
        'resnet50': 'layer4',
        'wrn34': 'block3',
        'tv_resnet50': 'layer2',
    }.get(arch, 'last')
