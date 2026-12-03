'''
ImageNet classifiers used in the paper, as staged models (see sr_models.StagedModel).
'''
import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torchvision
import torchvision.transforms as T
from classification.sr_models import staged_torchvision_resnet, staged_timm_vit


def build_imagenet_model(arch, checkpoint=None):
    '''
    Returns (staged model, preprocessing without normalization)
    '''

    if arch == 'tv_resnet50':
        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        if checkpoint:
            model.load_state_dict(torch.load(checkpoint, map_location='cpu'))
        transform = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])
        return staged_torchvision_resnet(model.eval()), transform

    import timm
    model = timm.create_model(arch, pretrained=checkpoint is None)
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location='cpu'))

    config = timm.data.resolve_data_config({}, model=model)
    size = config['input_size'][-1]
    transform = T.Compose([
        T.Resize(int(round(size / config.get('crop_pct', 0.875))),
                 interpolation=T.InterpolationMode.BICUBIC if config.get('interpolation') == 'bicubic'
                 else T.InterpolationMode.BILINEAR),
        T.CenterCrop(size),
        T.ToTensor()])

    return staged_timm_vit(model.eval(), mean=config['mean'], std=config['std']), transform
