'''
Stochastic resonance (SR) latent ensembles.

D. Lao, Y. Zhang, H. E. Oskouie, Y. Wu, A. Wong, and S. Soatto.
Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles.
NeurIPS 2026. https://arxiv.org/abs/2510.03224

    phi_hat(x) = 1/N sum_i A_{g_i}( phi( g_i(x) ) )                           (Eq. 1)

g_i are small transformations of the input (integer translations by default,
rotations as an alternative, Appendix E.2). A_g maps a feature map back to the
reference frame: nearest-neighbor upsample to the input pixel lattice, apply the
inverse transformation there, average all aligned maps, then average-pool back
to the feature resolution. Non-spatial outputs (e.g. a ViT CLS token) are averaged
across transformations.

The encoder phi may return a tensor or a (nested) list/tuple of tensors.
4D tensors (N x C x h x w) are treated as spatial feature maps.
'''
import math
import torch
import torch.nn.functional as F


FILL_MODES = ['zero', 'reflect', 'replicate', 'circular']
AGGREGATIONS = ['mean', 'valid']
# How A_g realigns a feature map (see StochasticResonance)
ALIGNMENTS = ['lattice', 'bilinear', 'feature_nearest', 'feature_integer']


'''
Transformations
'''
def translate(x, u, v, fill='zero'):
    '''
    Integer translation: out[..., y, x] = in[..., y - v, x - u]

    Exact on the pixel lattice (pad + crop, no interpolation) and differentiable.

    Args:
        x : tensor
            ... x H x W tensor (at least 3D for non-zero fill modes)
        u : int
            horizontal shift (positive moves content right)
        v : int
            vertical shift (positive moves content down)
        fill : str
            how samples outside the lattice are filled: zero, reflect, replicate, circular

    Returns:
        tensor : ... x H x W translated tensor
    '''

    if u == 0 and v == 0:
        return x

    if fill == 'circular':
        return torch.roll(x, shifts=(v, u), dims=(-2, -1))

    n_height, n_width = x.shape[-2:]

    padding_left, padding_right = max(u, 0), max(-u, 0)
    padding_top, padding_bottom = max(v, 0), max(-v, 0)
    padding = (padding_left, padding_right, padding_top, padding_bottom)

    if fill == 'zero':
        x = F.pad(x, padding)
    elif fill in ['reflect', 'replicate']:
        shape = x.shape
        x = F.pad(x.reshape(-1, *shape[-3:]) if x.dim() > 4 else x, padding, mode=fill)
        x = x.reshape(*shape[:-2], *x.shape[-2:])
    else:
        raise ValueError('Unsupported fill mode: {}'.format(fill))

    y0 = padding_top - v
    x0 = padding_left - u

    return x[..., y0:y0 + n_height, x0:x0 + n_width]


def rotate(x, theta, fill='zero'):
    '''
    Rotation about the image center by theta degrees (bilinear resampling)

    Args:
        x : tensor
            N x C x H x W tensor
        theta : float
            angle in degrees (counter-clockwise)
        fill : str
            zero or replicate (border)

    Returns:
        tensor : N x C x H x W rotated tensor
    '''

    if theta == 0:
        return x

    n_batch, _, n_height, n_width = x.shape
    angle = math.radians(theta)
    cos, sin = math.cos(angle), math.sin(angle)

    # Inverse mapping in normalized coordinates, accounting for aspect ratio
    aspect = n_width / n_height
    matrix = x.new_tensor([
        [cos, -sin / aspect, 0.0],
        [sin * aspect, cos, 0.0]])

    grid = F.affine_grid(
        matrix.unsqueeze(0).expand(n_batch, 2, 3),
        size=list(x.shape),
        align_corners=False)

    return F.grid_sample(
        x, grid,
        mode='bilinear',
        padding_mode='zeros' if fill == 'zero' else 'border',
        align_corners=False)


class Translation(object):
    '''
    Integer pixel translation g_{u,v}
    '''

    def __init__(self, u, v):
        self.u = int(u)
        self.v = int(v)

    def is_identity(self):
        return self.u == 0 and self.v == 0

    def apply(self, x, fill='zero'):
        return translate(x, self.u, self.v, fill=fill)

    def invert(self, x, fill='zero'):
        return translate(x, -self.u, -self.v, fill=fill)

    def __repr__(self):
        return 'Translation({}, {})'.format(self.u, self.v)


class Rotation(object):
    '''
    Rotation about the image center by theta degrees
    '''

    def __init__(self, theta):
        self.theta = float(theta)

    def is_identity(self):
        return self.theta == 0

    def apply(self, x, fill='zero'):
        return rotate(x, self.theta, fill=fill)

    def invert(self, x, fill='zero'):
        return rotate(x, -self.theta, fill=fill)

    def __repr__(self):
        return 'Rotation({})'.format(self.theta)


def translation_set(d_x, d_y=None):
    '''
    Bounded integer translations {(u, v) : |u| <= d_x, |v| <= d_y}, N = (2 d_x + 1)(2 d_y + 1)
    '''

    d_y = d_x if d_y is None else d_y

    return [
        Translation(u, v)
        for v in range(-d_y, d_y + 1)
        for u in range(-d_x, d_x + 1)
    ]


def rotation_set(level, step=1.0):
    '''
    Rotations matched in count to translation level d: N = (2d + 1)^2 angles,
    uniformly spaced by step degrees and centered at 0
    '''

    n = (2 * level + 1) ** 2
    half = (n - 1) // 2

    return [Rotation(k * step) for k in range(-half, half + 1)]


def make_transforms(level, family='translation', d_y=None, rotation_step=1.0):
    '''
    Builds the set of purposeful perturbations

    Args:
        level : int
            resonance level d (translation radius d_x)
        family : str
            translation or rotation
        d_y : int
            vertical translation radius (defaults to level)
        rotation_step : float
            spacing between angles in degrees

    Returns:
        list : transformations
    '''

    if family == 'translation':
        return translation_set(level, d_y)
    elif family == 'rotation':
        return rotation_set(level, rotation_step)
    else:
        raise ValueError('Unsupported transformation family: {}'.format(family))


'''
Structure helpers for encoder outputs
'''
def _flatten(output):
    '''
    Flattens a (nested) list/tuple of outputs into leaves plus a rebuild function
    '''

    if isinstance(output, (list, tuple)):
        leaves, builders = [], []
        for item in output:
            item_leaves, item_builder = _flatten(item)
            builders.append((len(item_leaves), item_builder))
            leaves.extend(item_leaves)

        container = type(output)

        def build(values):
            items, start = [], 0
            for count, builder in builders:
                items.append(builder(values[start:start + count]))
                start += count
            return container(items)

        return leaves, build

    return [output], lambda values: values[0]


def _is_spatial(value):
    return torch.is_tensor(value) and value.dim() == 4


def _round_half_away(value):
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def _align_translation_at_feature_resolution(feature, g, stride_y, stride_x, fill):
    '''
    Exact feature-resolution equivalent of
        adaptive_avg_pool(invert_g(nearest_upsample(feature, stride)), feature size)
    for an integer translation g when the input size is an integer multiple (stride) of the
    feature size, for zero and circular fill.

    Along one axis, inverting a shift of u = q * s + r pixels (0 <= r < s) and averaging each
    s-pixel block gives ((s - r) * f[j + q] + r * f[j + q + 1]) / s: a fractional shift of the
    feature map by u / s cells with linear weights. Memory stays at feature resolution
    instead of the input pixel lattice.
    '''

    q_x, r_x = divmod(g.u, stride_x)
    q_y, r_y = divmod(g.v, stride_y)
    terms_x = [(q_x, (stride_x - r_x) / stride_x)] + ([(q_x + 1, r_x / stride_x)] if r_x else [])
    terms_y = [(q_y, (stride_y - r_y) / stride_y)] + ([(q_y + 1, r_y / stride_y)] if r_y else [])

    aligned = 0
    for k_y, w_y in terms_y:
        for k_x, w_x in terms_x:
            # translate(f, -k_x, -k_y)[j] = f[j + k]
            aligned = aligned + (w_y * w_x) * translate(feature, -k_x, -k_y, fill=fill)
    return aligned


'''
Stochastic resonance
'''
class StochasticResonance(torch.nn.Module):
    '''
    Wraps an encoder phi so that its output is the stochastic resonance latent ensemble (Eq. 1)

    Args:
        encoder : callable
            maps N x C x H x W images to features (tensor or nested list/tuple)
        transforms : list
            purposeful perturbations (see make_transforms); the identity should be included
        chunk_size : int
            number of transformations forwarded through the encoder at once (0 for all)
        fill : str
            boundary handling for samples outside the lattice: zero (paper default), reflect,
            replicate, circular (Appendix M); used for both the input transform and the alignment
        aggregation : str
            mean: average over all N transformations
            valid: average each location only over transformations that did not fill it
        align : str
            lattice (paper, Section 3): nearest-neighbor upsampling to the input pixel lattice,
                inverse integer shift, average pooling back; equivalently a bilinear fractional
                shift of the feature map by (u, v) / stride
            bilinear: as lattice, with bilinear instead of nearest-neighbor upsampling
            feature_nearest: shift the feature map by (u, v) / stride rounded to whole cells
                (nearest-neighbor resampling at feature resolution)
            feature_integer: shift the feature map by (u, v) whole cells, ignoring the stride
    '''

    # Compute alignment at feature resolution when exact (see _align_translation_at_feature_resolution)
    use_feature_resolution = True

    def __init__(self, encoder, transforms, chunk_size=0, fill='zero', aggregation='mean', align='lattice'):
        super(StochasticResonance, self).__init__()

        assert len(transforms) > 0
        assert align in ALIGNMENTS, 'Invalid align: {}, available: {}'.format(align, ALIGNMENTS)
        if align.startswith('feature'):
            assert aggregation == 'mean', '{} alignment supports mean aggregation only'.format(align)
            assert all(isinstance(g, Translation) for g in transforms), \
                '{} alignment supports translations only'.format(align)
        assert fill in FILL_MODES, 'Invalid fill: {}, available: {}'.format(fill, FILL_MODES)
        assert aggregation in AGGREGATIONS, \
            'Invalid aggregation: {}, available: {}'.format(aggregation, AGGREGATIONS)

        self.encoder = encoder
        self.transforms = list(transforms)
        self.chunk_size = chunk_size
        self.fill = fill
        self.aggregation = aggregation
        self.align = align

    def n_transform(self):
        return len(self.transforms)

    def forward(self, x):
        '''
        Args:
            x : tensor
                N x C x H x W input images

        Returns:
            same structure and shapes as encoder(x)
        '''

        if len(self.transforms) == 1 and self.transforms[0].is_identity():
            return self.encoder(x)

        n_batch, _, n_height, n_width = x.shape
        chunk_size = self.chunk_size if self.chunk_size > 0 else len(self.transforms)

        sums = None
        shapes = None
        build = None

        for start in range(0, len(self.transforms), chunk_size):
            chunk = self.transforms[start:start + chunk_size]

            # g_i(x) for every transformation in this chunk, concatenated along batch
            x_transformed = torch.cat([g.apply(x, fill=self.fill) for g in chunk], dim=0)

            leaves, build = _flatten(self.encoder(x_transformed))

            if sums is None:
                sums = [None] * len(leaves)
                shapes = [None] * len(leaves)

            for index, leaf in enumerate(leaves):

                if not torch.is_tensor(leaf) or leaf.dim() == 0 or leaf.shape[0] != len(chunk) * n_batch:
                    # Not batched per transformation: keep as is
                    sums[index] = leaf
                    shapes[index] = 'constant'
                    continue

                leaf = leaf.view(len(chunk), n_batch, *leaf.shape[1:])

                if not _is_spatial(leaf[0]):
                    # Non-spatial (e.g. CLS token): plain average across transformations
                    aligned = leaf.sum(dim=0)
                    shapes[index] = 'vector'
                else:
                    f_height, f_width = leaf.shape[-2:]

                    fast = (self.align == 'lattice' and self.use_feature_resolution and self.aggregation == 'mean' and self.fill in ('zero', 'circular')
                            and n_height % f_height == 0 and n_width % f_width == 0
                            and all(isinstance(g, Translation) for g in chunk))

                    aligned = 0
                    if self.align.startswith('feature'):
                        # Realign directly at feature resolution by whole cells
                        shapes[index] = 'feature'
                        for i, g in enumerate(chunk):
                            if self.align == 'feature_integer':
                                du, dv = g.u, g.v
                            else:
                                du = _round_half_away(g.u * f_width / n_width)
                                dv = _round_half_away(g.v * f_height / n_height)
                            aligned = aligned + translate(leaf[i], -du, -dv, fill=self.fill)
                    elif fast:
                        # Same result as below, computed at feature resolution
                        shapes[index] = 'feature'
                        for i, g in enumerate(chunk):
                            aligned = aligned + _align_translation_at_feature_resolution(
                                leaf[i], g, n_height // f_height, n_width // f_width, self.fill)
                    else:
                        shapes[index] = (f_height, f_width)
                        for i, g in enumerate(chunk):
                            # Upsample to the input pixel lattice, then invert g
                            if self.align == 'bilinear':
                                feature = F.interpolate(leaf[i], size=(n_height, n_width), mode='bilinear',
                                                        align_corners=False)
                            else:
                                feature = F.interpolate(leaf[i], size=(n_height, n_width), mode='nearest')
                            aligned = aligned + g.invert(feature, fill=self.fill)

                sums[index] = aligned if sums[index] is None else sums[index] + aligned

        n = float(len(self.transforms))

        normalizer = n
        if self.aggregation == 'valid':
            ones = x.new_ones(1, 1, n_height, n_width)
            normalizer = sum(g.invert(g.apply(ones, fill='zero'), fill='zero') for g in self.transforms)
            normalizer = torch.clamp(normalizer, min=1e-6)

        outputs = []
        for value, shape in zip(sums, shapes):
            if shape == 'constant':
                outputs.append(value)
            elif shape in ('vector', 'feature'):
                outputs.append(value / n)
            else:
                ensemble = value / normalizer
                # Average pool back to the original feature resolution
                outputs.append(F.adaptive_avg_pool2d(ensemble, output_size=shape))

        return build(outputs)


class OutputEnsemble(torch.nn.Module):
    '''
    Output-space ensemble baseline (TTE-style): applies the same transformations to the
    input, runs the full model, aligns dense outputs back (if align_output) and averages

    Args:
        model : callable
            full model
        transforms : list
            transformations
        align_output : bool
            invert transformations on 4D outputs (dense prediction); classification logits
            are averaged directly
        fill : str
            boundary handling
    '''

    def __init__(self, model, transforms, align_output=True, fill='zero'):
        super(OutputEnsemble, self).__init__()

        self.model = model
        self.transforms = list(transforms)
        self.align_output = align_output
        self.fill = fill

    def forward(self, *inputs):

        total = None
        for g in self.transforms:
            output = self.model(*[g.apply(x, fill=self.fill) for x in inputs])
            if self.align_output and _is_spatial(output):
                output = g.invert(output, fill=self.fill)
            total = output if total is None else total + output

        return total / float(len(self.transforms))


class LatentNoise(torch.nn.Module):
    '''
    Adds Gaussian noise to every spatial feature map, scaled by the per-channel
    standard deviation of that map (latent smoothing baseline / feature-space stochasticity)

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

        leaves, build = _flatten(self.encoder(x))

        outputs = []
        for leaf in leaves:
            if _is_spatial(leaf):
                scale = leaf.detach().flatten(2).std(dim=2)[..., None, None]
                leaf = leaf + self.sigma * scale * torch.randn_like(leaf)
            outputs.append(leaf)

        return build(outputs)


'''
Installing wrappers into existing networks
'''
def unwrap_network(network):
    '''
    Returns the underlying nn.Module if wrapped by (Distributed)DataParallel
    '''

    if isinstance(network, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
        return network.module
    return network


def install_wrapper(network, attribute, wrapper_factory):
    '''
    Replaces network.<attribute> by wrapper_factory(original)

    The wrapper is stored in the instance __dict__ (bypassing nn.Module registration),
    so it shadows submodules as well as methods and leaves the state dict untouched;
    remove_wrapper restores the original.

    Args:
        network : torch.nn.Module
            network with the attribute or method to wrap
        attribute : str
            name of the encoder attribute, e.g. feature_extraction
        wrapper_factory : callable
            maps the original encoder to the wrapped encoder
    '''

    network = unwrap_network(network)
    remove_wrapper(network, attribute)

    if not hasattr(network, attribute):
        raise ValueError('{} has no attribute {} to wrap'.format(type(network).__name__, attribute))

    object.__setattr__(network, attribute, wrapper_factory(getattr(network, attribute)))


def remove_wrapper(network, attribute):
    '''
    Removes a wrapper installed by install_wrapper (no-op if none)
    '''

    network = unwrap_network(network)

    if attribute in network.__dict__:
        object.__delattr__(network, attribute)


def aligned_members(encoder, x, transforms, fill='zero', leaf=None):
    '''
    Returns the individual aligned ensemble members A_{g_i}(phi(g_i(x))), pooled back to the
    feature resolution, for analysis (feature alignment, Table 14; perturbation-term
    correlation, Table 7).

    Args:
        encoder : callable
            maps images to features
        x : tensor
            N x C x H x W images
        transforms : list
            transformations
        fill : str
            boundary handling
        leaf : int
            index of the spatial output to use if the encoder returns several
            (default: the first 4D tensor)

    Returns:
        list[tensor] : one N x K x h x w aligned feature map per transformation
    '''

    n_height, n_width = x.shape[-2:]
    members = []

    for g in transforms:
        leaves, _ = _flatten(encoder(g.apply(x, fill=fill)))
        spatial = [value for value in leaves if _is_spatial(value)]
        feature = spatial[leaf or 0]

        f_height, f_width = feature.shape[-2:]
        feature = F.interpolate(feature, size=(n_height, n_width), mode='nearest')
        feature = g.invert(feature, fill=fill)
        members.append(F.adaptive_avg_pool2d(feature, output_size=(f_height, f_width)))

    return members
