from sr.core import (
    translate, rotate, Translation, Rotation, translation_set, rotation_set, make_transforms,
    StochasticResonance, OutputEnsemble, LatentNoise,
    install_wrapper, remove_wrapper, unwrap_network, aligned_members,
    FILL_MODES, AGGREGATIONS, ALIGNMENTS)
from sr import attacks, utils


def add_sr_arguments(parser, default_level=1):
    '''
    Adds the common stochastic resonance command line options to an argparse parser
    '''

    group = parser.add_argument_group('stochastic resonance')
    group.add_argument('--sr_levels', type=int, nargs='+', default=[default_level],
        help='Resonance levels d to evaluate; N = (2d+1)^2 transformations; 0 disables SR')
    group.add_argument('--sr_family', type=str, default='translation', choices=['translation', 'rotation'],
        help='Purposeful perturbations (Appendix E.2)')
    group.add_argument('--sr_rotation_step', type=float, default=1.0,
        help='Angle spacing in degrees for rotations')
    group.add_argument('--sr_fill', type=str, default='zero', choices=FILL_MODES,
        help='Boundary handling (Appendix M)')
    group.add_argument('--sr_aggregation', type=str, default='mean', choices=AGGREGATIONS,
        help='mean over all transformations or over valid ones only')
    group.add_argument('--sr_align', type=str, default='lattice', choices=ALIGNMENTS,
        help='How features are realigned (see sr.core.StochasticResonance)')
    group.add_argument('--sr_chunk_size', type=int, default=0,
        help='Transformations per encoder forward pass (0 for all at once)')
    return group


def sr_from_args(encoder, args, level):
    '''
    Builds a StochasticResonance wrapper for one level from parsed arguments
    '''

    return StochasticResonance(
        encoder,
        make_transforms(level, family=args.sr_family, rotation_step=args.sr_rotation_step),
        chunk_size=args.sr_chunk_size,
        fill=args.sr_fill,
        aggregation=args.sr_aggregation,
        align=getattr(args, 'sr_align', 'lattice'))
