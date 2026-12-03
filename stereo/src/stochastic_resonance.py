'''
Stereo adapter for the shared stochastic resonance package (sr/ at the repository root).

D. Lao, Y. Zhang, H. E. Oskouie, Y. Wu, A. Wong, and S. Soatto.
Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles.
NeurIPS 2026. https://arxiv.org/abs/2510.03224

SR is applied to the stereo network's feature extractor (before cost volume
construction), for the left and right image separately.
'''
import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from sr.core import (  # noqa: E402
    translate, translation_set, LatentNoise, install_wrapper, remove_wrapper, unwrap_network)
from sr.core import StochasticResonance as _StochasticResonance  # noqa: E402


DEFENSE_METHOD_AVAILABLE = [
    'none',
    'stochastic_resonance',
    'randomized_smoothing',
    'latent_smoothing'
]

SR_BOUNDARY_AVAILABLE = ['zero', 'valid', 'reflect', 'replicate', 'circular']


def StochasticResonance(encoder, d_x=1, d_y=1, chunk_size=0, boundary='zero'):
    '''
    Builds the SR wrapper used for stereo feature extractors

    Args:
        encoder : callable
            feature extractor
        d_x, d_y : int
            maximum horizontal / vertical translation in pixels
        chunk_size : int
            translations per encoder pass (0 for all)
        boundary : str
            zero (paper), valid (zero fill, average over valid translations only),
            reflect, replicate, circular
    '''

    assert boundary in SR_BOUNDARY_AVAILABLE, \
        'Invalid boundary: {}, available: {}'.format(boundary, SR_BOUNDARY_AVAILABLE)

    fill = 'zero' if boundary == 'valid' else boundary
    aggregation = 'valid' if boundary == 'valid' else 'mean'

    return _StochasticResonance(
        encoder,
        translation_set(d_x, d_y),
        chunk_size=chunk_size,
        fill=fill,
        aggregation=aggregation)


def install_feature_wrapper(network, wrapper_factory):
    install_wrapper(network, 'feature_extraction', wrapper_factory)


def remove_feature_wrapper(network):
    remove_wrapper(network, 'feature_extraction')
