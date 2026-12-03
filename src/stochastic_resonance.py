'''
Test-time defenses for stereo networks.

Implements the stochastic resonance (SR) latent ensemble of

D. Lao, Y. Zhang, H. E. Oskouie, Y. Wu, A. Wong, and S. Soatto.
Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles.
NeurIPS 2026. https://arxiv.org/abs/2510.03224

    phi_hat(x) = 1/N sum_i A_{g_i}( phi( g_i(x) ) )                         (Eq. 1)

where g_i are integer-pixel translations (u, v) with |u| <= d_x, |v| <= d_y,
N = (2 d_x + 1)(2 d_y + 1), and A_g aligns a feature map back to the reference
frame: nearest-neighbor upsample to the input lattice, apply the inverse integer
translation there, average all aligned maps, then average-pool back to the
feature resolution.

Also implements the two baselines used in Table 3 of the paper:
    - randomized smoothing (Cohen et al., 2019): average outputs over Gaussian-noised inputs
    - latent smoothing (Addepalli et al., 2021): average outputs over Gaussian-noised features
'''
import torch
import torch.nn.functional as F


DEFENSE_METHOD_AVAILABLE = [
    'none',
    'stochastic_resonance',
    'randomized_smoothing',
    'latent_smoothing'
]

SR_BOUNDARY_AVAILABLE = ['zero', 'valid']


def translate(x, u, v):
    '''
    Integer translation with zero fill: out[..., y, x] = in[..., y - v, x - u]

    Implemented as pad + crop so that it is exact on the pixel lattice (no
    interpolation) and differentiable (adaptive attacks can backprop through it).

    Args:
        x : tensor
            ... x H x W tensor
        u : int
            horizontal shift (positive moves content right)
        v : int
            vertical shift (positive moves content down)

    Returns:
        tensor : ... x H x W translated tensor
    '''

    if u == 0 and v == 0:
        return x

    n_height, n_width = x.shape[-2:]

    padding_left = max(u, 0)
    padding_right = max(-u, 0)
    padding_top = max(v, 0)
    padding_bottom = max(-v, 0)

    x = F.pad(x, (padding_left, padding_right, padding_top, padding_bottom))

    y0 = padding_top - v
    x0 = padding_left - u

    return x[..., y0:y0 + n_height, x0:x0 + n_width]


def translation_set(d_x, d_y):
    '''
    Enumerates bounded integer translations {(u, v) : |u| <= d_x, |v| <= d_y}

    Args:
        d_x : int
            maximum horizontal shift
        d_y : int
            maximum vertical shift

    Returns:
        list[tuple[int, int]] : (2 d_x + 1)(2 d_y + 1) translations
    '''

    return [
        (u, v)
        for v in range(-d_y, d_y + 1)
        for u in range(-d_x, d_x + 1)
    ]


def _as_list(features):
    '''
    Normalizes encoder output to a list of N x K x h x w tensors, remembering the container type
    '''

    if torch.is_tensor(features):
        return [features], None
    elif isinstance(features, (list, tuple)):
        return list(features), type(features)
    else:
        raise ValueError('Unsupported feature type: {}'.format(type(features)))


def _from_list(features, container):

    if container is None:
        return features[0]
    return container(features)


class StochasticResonance(torch.nn.Module):
    '''
    Wraps an encoder phi so that its output is the stochastic resonance latent ensemble (Eq. 1)

    The encoder may return a single feature map or a list/tuple of feature maps
    (e.g. a feature pyramid); every spatial (4D) map is ensembled at its own
    resolution, anything else is passed through from the untranslated input.

    Args:
        encoder : callable
            maps N x C x H x W images to features
        d_x : int
            maximum horizontal translation in pixels
        d_y : int
            maximum vertical translation in pixels
        chunk_size : int
            number of translations forwarded through the encoder at once (0 for all)
        boundary : str
            zero: average aligned maps over all N translations (zero fill, as in the paper)
            valid: average each location only over translations that did not zero-fill it
    '''

    def __init__(self, encoder, d_x=1, d_y=1, chunk_size=0, boundary='zero'):
        super(StochasticResonance, self).__init__()

        assert d_x >= 0 and d_y >= 0, 'Translation radius must be non-negative'
        assert boundary in SR_BOUNDARY_AVAILABLE, \
            'Invalid boundary: {}, available: {}'.format(boundary, SR_BOUNDARY_AVAILABLE)

        self.encoder = encoder
        self.d_x = d_x
        self.d_y = d_y
        self.chunk_size = chunk_size
        self.boundary = boundary
        self.translations = translation_set(d_x, d_y)

    def n_translation(self):
        return len(self.translations)

    def forward(self, x):
        '''
        Args:
            x : tensor
                N x C x H x W input images

        Returns:
            tensor or list[tensor] : ensembled features with the same structure and shapes as encoder(x)
        '''

        if self.d_x == 0 and self.d_y == 0:
            return self.encoder(x)

        n_batch, _, n_height, n_width = x.shape

        translations = self.translations
        chunk_size = self.chunk_size if self.chunk_size > 0 else len(translations)

        sums = None
        shapes = None
        passthrough = None
        container = None

        for start in range(0, len(translations), chunk_size):
            chunk = translations[start:start + chunk_size]

            # g_i(x) for every translation in this chunk, concatenated along batch
            x_translated = torch.cat([translate(x, u, v) for (u, v) in chunk], dim=0)

            features, container = _as_list(self.encoder(x_translated))

            if sums is None:
                sums = [None] * len(features)
                shapes = [None] * len(features)
                passthrough = [None] * len(features)

            for level, feature in enumerate(features):

                if not torch.is_tensor(feature) or feature.dim() != 4:
                    # Non-spatial output: keep the value from the identity translation
                    if (0, 0) in chunk:
                        index = chunk.index((0, 0))
                        passthrough[level] = feature[index * n_batch:(index + 1) * n_batch] \
                            if torch.is_tensor(feature) else feature
                    continue

                n_channel, f_height, f_width = feature.shape[1:]
                shapes[level] = (f_height, f_width)

                # Upsample to the input pixel lattice (nearest neighbor)
                feature = F.interpolate(feature, size=(n_height, n_width), mode='nearest')
                feature = feature.view(len(chunk), n_batch, n_channel, n_height, n_width)

                # A_{g_i}: inverse integer translation on the pixel lattice, then accumulate
                aligned = sum(
                    translate(feature[i], -u, -v) for i, (u, v) in enumerate(chunk))

                sums[level] = aligned if sums[level] is None else sums[level] + aligned

        # Normalizer: N for zero fill, per-pixel count of valid translations otherwise
        if self.boundary == 'valid':
            ones = x.new_ones(1, 1, n_height, n_width)
            normalizer = sum(translate(ones, -u, -v) for (u, v) in translations)
            normalizer = torch.clamp(normalizer, min=1.0)
        else:
            normalizer = float(len(translations))

        outputs = []
        for level in range(len(sums)):
            if sums[level] is None:
                outputs.append(passthrough[level])
                continue

            ensemble = sums[level] / normalizer

            # Average pool back to the original feature resolution
            outputs.append(F.adaptive_avg_pool2d(ensemble, output_size=shapes[level]))

        return _from_list(outputs, container)


class LatentNoise(torch.nn.Module):
    '''
    Wraps an encoder and adds Gaussian noise to every spatial feature map,
    scaled by the per-channel standard deviation of that map

    Args:
        encoder : callable
            maps N x C x H x W images to features
        sigma : float
            noise standard deviation relative to per-channel feature std
    '''

    def __init__(self, encoder, sigma=0.1):
        super(LatentNoise, self).__init__()

        self.encoder = encoder
        self.sigma = sigma

    def forward(self, x):

        features, container = _as_list(self.encoder(x))

        outputs = []
        for feature in features:
            if torch.is_tensor(feature) and feature.dim() == 4:
                scale = feature.detach().flatten(2).std(dim=2)[..., None, None]
                feature = feature + self.sigma * scale * torch.randn_like(feature)
            outputs.append(feature)

        return _from_list(outputs, container)


def unwrap_network(network):
    '''
    Returns the underlying nn.Module if wrapped by DataParallel
    '''

    if isinstance(network, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
        return network.module
    return network


def install_feature_wrapper(network, wrapper_factory):
    '''
    Replaces network.feature_extraction by wrapper_factory(original_feature_extraction)

    The wrapper is stored in the instance __dict__ (bypassing nn.Module registration),
    so it shadows both submodules (PSMNet, DeepPruner) and methods (AANet) and leaves
    the state dict untouched; remove_feature_wrapper restores the original.

    Args:
        network : torch.nn.Module
            stereo network with a feature_extraction attribute or method
        wrapper_factory : callable
            maps the original encoder to the wrapped encoder
    '''

    network = unwrap_network(network)
    remove_feature_wrapper(network)

    if not hasattr(network, 'feature_extraction'):
        raise ValueError('{} has no feature_extraction to wrap'.format(type(network).__name__))

    object.__setattr__(network, 'feature_extraction', wrapper_factory(network.feature_extraction))


def remove_feature_wrapper(network):
    '''
    Removes a wrapper installed by install_feature_wrapper (no-op if none)
    '''

    network = unwrap_network(network)

    if 'feature_extraction' in network.__dict__:
        object.__delattr__(network, 'feature_extraction')
