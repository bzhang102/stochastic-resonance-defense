'''
CLIP image encoder with stochastic resonance (Section 4.3, Appendix J).

Spatial features are taken from the second-to-last layer of the vision transformer
(patch tokens reshaped to a 2D map, plus the CLS token), aggregated with SR, and the last
layer, post-LayerNorm (on CLS) and visual projection are run once on the aggregated tokens.

CLIPImageEncoder.encode_image(x) takes [0, 1] images at the model resolution and can be
used as the image encoder in other CLIP defenses (e.g. TTC, CSR).
'''
import inspect, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from sr.core import StochasticResonance, make_transforms
from sr.utils import Normalize, CLIP_MEAN, CLIP_STD


class CLIPImageEncoder(nn.Module):
    '''
    Args:
        model : transformers.CLIPModel
        level : int
            resonance level d (0 disables SR)
        sr_layer : int
            number of encoder layers run under SR (default: all but the last)
        fill, aggregation, chunk_size, family, rotation_step : SR options
    '''

    def __init__(self, model, level=0, sr_layer=None, fill='zero', aggregation='mean', chunk_size=0,
                 family='translation', rotation_step=1.0, align='lattice'):
        super(CLIPImageEncoder, self).__init__()

        self.model = model
        self.vision = model.vision_model
        self.normalize = Normalize(CLIP_MEAN, CLIP_STD)
        self.patch_size = model.config.vision_config.patch_size
        self.n_layer = len(self.vision.encoder.layers)
        self.sr_layer = self.n_layer - 1 if sr_layer is None else sr_layer
        self.level = level
        self.sr_options = dict(fill=fill, aggregation=aggregation, chunk_size=chunk_size, align=align)
        self.family = family
        self.rotation_step = rotation_step

    def _run_layers(self, hidden, start, end):
        for layer in self.vision.encoder.layers[start:end]:
            # transformers < 5: (hidden, attention_mask, causal_attention_mask) -> tuple
            # transformers >= 5: (hidden, attention_mask) -> tensor
            if 'causal_attention_mask' in inspect.signature(layer.forward).parameters:
                output = layer(hidden, None, None)
            else:
                output = layer(hidden, None)
            hidden = output[0] if isinstance(output, (tuple, list)) else output
        return hidden

    def spatial_encoder(self, x):
        '''
        Normalized pixels -> (patch map N x C x h x w, CLS N x C) after sr_layer layers
        '''

        n_batch, _, height, width = x.shape
        hidden = self.vision.pre_layrnorm(self.vision.embeddings(x))
        hidden = self._run_layers(hidden, 0, self.sr_layer)
        h, w = height // self.patch_size, width // self.patch_size
        patch_map = hidden[:, 1:].transpose(1, 2).reshape(n_batch, -1, h, w)
        return patch_map, hidden[:, 0]

    def encode_image(self, x, normalize_output=True):
        z = self.normalize(x)
        encoder = self.spatial_encoder
        if self.level > 0:
            encoder = StochasticResonance(
                encoder, make_transforms(self.level, self.family, rotation_step=self.rotation_step),
                **self.sr_options)
        patch_map, cls_token = encoder(z)

        hidden = torch.cat([cls_token.unsqueeze(1), patch_map.flatten(2).transpose(1, 2)], dim=1)
        hidden = self._run_layers(hidden, self.sr_layer, self.n_layer)
        embedding = self.model.visual_projection(self.vision.post_layernorm(hidden[:, 0]))
        return F.normalize(embedding, dim=-1) if normalize_output else embedding

    def forward(self, x):
        return self.encode_image(x)


def projected_features(output):
    '''
    CLIPModel.get_{image,text}_features: a tensor in transformers < 5, an output object
    with the projected embedding in pooler_output in transformers >= 5
    '''

    return output if torch.is_tensor(output) else output.pooler_output


def clip_preprocess(size):
    '''
    CLIP resize (shortest side, bicubic) + center crop, without normalization ([0, 1] output)
    '''

    return T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(size),
        T.ToTensor()])


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, batch_size=256):
    embeddings = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[start:start + batch_size], padding=True, truncation=True, return_tensors='pt').to(device)
        embeddings.append(F.normalize(projected_features(model.get_text_features(**tokens)), dim=-1))
    return torch.cat(embeddings)
