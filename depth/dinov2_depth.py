'''
DINOv2 backbone + released NYU linear depth head, reimplemented without mmcv.

Mirrors dinov2/hub/depthers.py and dinov2/hub/depth/decode_heads.py (BNHead, "linear"):
    - backbone.get_intermediate_layers(x, n=[last], reshape=True, return_class_token=True, norm=False)
    - CLS token broadcast over the patch grid and concatenated: 2 * embed_dim channels
    - bilinear upsample x4 (align_corners=False), 1x1 conv to 256 bins (no BatchNorm)
    - "linear" normalization: p = (relu(z) + 0.1) / sum(relu(z) + 0.1); depth = sum_k p_k * bin_k
    - bins = linspace(min_depth, max_depth, 256), uniform; clamp; bilinear resize to the input size
Input: RGB in [0, 1], normalized with ImageNet mean / std, center-padded to a multiple of 14.

Note: the hub builder hardcodes max_depth = 80 while the NYU head was trained with
max_depth = 10 (config and _get_depth_range); 10 is used by default here.
'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from sr.utils import Normalize, IMAGENET_MEAN, IMAGENET_STD


HEAD_URL = 'https://dl.fbaipublicfiles.com/dinov2/{name}/{name}_nyu_linear_head.pth'
LAST_LAYER = {'dinov2_vits14': 11, 'dinov2_vitb14': 11, 'dinov2_vitl14': 23, 'dinov2_vitg14': 39}


class LinearDepthHead(nn.Module):

    def __init__(self, embed_dim, n_bins=256, min_depth=0.001, max_depth=10.0, upsample=4):
        super(LinearDepthHead, self).__init__()
        self.conv_depth = nn.Conv2d(2 * embed_dim, n_bins, kernel_size=1)
        self.upsample = upsample
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.register_buffer('bins', torch.linspace(min_depth, max_depth, n_bins), persistent=False)

    def forward(self, patch_map, cls_token):
        x = torch.cat([patch_map, cls_token[:, :, None, None].expand_as(patch_map)], dim=1)
        x = F.interpolate(x, scale_factor=self.upsample, mode='bilinear', align_corners=False)
        logit = torch.relu(self.conv_depth(x)) + 0.1
        prob = logit / logit.sum(dim=1, keepdim=True)
        depth = torch.einsum('ikmn,k->imn', prob, self.bins.to(prob.dtype)).unsqueeze(1)
        return torch.clamp(depth, self.min_depth, self.max_depth)


class DinoV2Depth(nn.Module):
    '''
    Monocular depth from [0, 1] RGB. self.encoder_wrapper (if set) wraps the backbone
    feature extraction, e.g. with stochastic resonance.
    '''

    def __init__(self, name='dinov2_vitb14', head_path=None, max_depth=10.0):
        super(DinoV2Depth, self).__init__()

        self.backbone = torch.hub.load('facebookresearch/dinov2', name).eval()
        self.layer = LAST_LAYER[name]
        self.patch_size = self.backbone.patch_size
        self.head = LinearDepthHead(self.backbone.embed_dim, max_depth=max_depth)
        self.normalize = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.encoder_wrapper = None

        if head_path is None:
            state = torch.hub.load_state_dict_from_url(HEAD_URL.format(name=name), map_location='cpu')
        else:
            state = torch.load(head_path, map_location='cpu')
        self.load_head(state)

    def load_head(self, checkpoint):
        state = checkpoint.get('state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
        weight = [v for k, v in state.items() if k.endswith('conv_depth.weight')]
        bias = [v for k, v in state.items() if k.endswith('conv_depth.bias')]
        assert len(weight) == 1 and len(bias) == 1, \
            'Could not find conv_depth weights in head checkpoint (keys: {})'.format(list(state.keys())[:10])
        assert weight[0].shape == self.head.conv_depth.weight.shape, \
            'Head shape {} != expected {}'.format(tuple(weight[0].shape), tuple(self.head.conv_depth.weight.shape))
        self.head.conv_depth.weight.data.copy_(weight[0])
        self.head.conv_depth.bias.data.copy_(bias[0])

    def center_pad(self, x):
        height, width = x.shape[-2:]
        pad_h = int(math.ceil(height / self.patch_size) * self.patch_size) - height
        pad_w = int(math.ceil(width / self.patch_size) * self.patch_size) - width
        return F.pad(x, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))

    def encoder(self, x):
        '''
        Returns (patch map N x C x h x w, CLS token N x C) at the head's input layer
        '''

        (patch_map, cls_token), = self.backbone.get_intermediate_layers(
            x, n=[self.layer], reshape=True, return_class_token=True, norm=False)
        return patch_map, cls_token

    def forward(self, x):
        size = x.shape[-2:]
        z = self.center_pad(self.normalize(x))
        encoder = self.encoder if self.encoder_wrapper is None else self.encoder_wrapper(self.encoder)
        patch_map, cls_token = encoder(z)
        depth = self.head(patch_map, cls_token)
        return F.interpolate(depth, size=size, mode='bilinear', align_corners=False)
