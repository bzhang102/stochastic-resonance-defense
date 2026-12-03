'''
Evaluates stochastic resonance (and smoothing baselines) as a test-time defense for stereo networks.

D. Lao, Y. Zhang, H. E. Oskouie, Y. Wu, A. Wong, and S. Soatto.
Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles.
NeurIPS 2026. https://arxiv.org/abs/2510.03224
'''
import argparse
import global_constants as settings
from defense_main import run


parser = argparse.ArgumentParser()

# Input filepaths
parser.add_argument('--image0_path',
    type=str, required=True, help='Path to list of left image paths')
parser.add_argument('--image1_path',
    type=str, required=True, help='Path to list of right image paths')
parser.add_argument('--ground_truth_path',
    type=str, required=True, help='Path to list of ground truth disparity paths')
parser.add_argument('--noise0_dirpath',
    type=str, default=None, help='Directory of left perturbations (.npy) from run_perturb_model.py; omit to evaluate clean images only')
parser.add_argument('--noise1_dirpath',
    type=str, default=None, help='Directory of right perturbations (.npy) from run_perturb_model.py')
# Run settings
parser.add_argument('--n_height',
    type=int, default=settings.N_HEIGHT, help='Height of each sample')
parser.add_argument('--n_width',
    type=int, default=settings.N_WIDTH, help='Width of each sample')
parser.add_argument('--n_sample_max',
    type=int, default=-1, help='Evaluate only the first n samples (-1 for all)')
# Stereo model settings
parser.add_argument('--stereo_method',
    type=str, default=settings.STEREO_METHOD, help='Stereo method available: %s' % settings.STEREO_METHOD_AVAILABLE)
parser.add_argument('--stereo_model_restore_path',
    type=str, default=settings.STEREO_MODEL_RESTORE_PATH, help='Path to restore model checkpoint')
# Defense settings
parser.add_argument('--defense_method',
    type=str, default='stochastic_resonance', help='Defense method available: %s' % settings.DEFENSE_METHOD_AVAILABLE)
parser.add_argument('--sr_level',
    type=int, default=None, help='Stochastic resonance level d; sets sr_d_x = sr_d_y = d')
parser.add_argument('--sr_d_x',
    type=int, default=settings.SR_D_X, help='Stochastic resonance: maximum horizontal translation (pixels)')
parser.add_argument('--sr_d_y',
    type=int, default=settings.SR_D_Y, help='Stochastic resonance: maximum vertical translation (pixels)')
parser.add_argument('--sr_chunk_size',
    type=int, default=settings.SR_CHUNK_SIZE, help='Stochastic resonance: translations per encoder pass (0 for all at once)')
parser.add_argument('--sr_boundary',
    type=str, default=settings.SR_BOUNDARY, help='Stochastic resonance boundary handling: zero, valid')
parser.add_argument('--n_sample_smoothing',
    type=int, default=settings.N_SAMPLE_SMOOTHING, help='Smoothing baselines: number of noise samples')
parser.add_argument('--sigma_smoothing',
    type=float, default=settings.SIGMA_SMOOTHING, help='Smoothing baselines: noise std (image space for randomized, relative to feature std for latent)')
parser.add_argument('--skip_clean',
    action='store_true', help='Do not evaluate clean images (only attacked)')
parser.add_argument('--save_outputs',
    action='store_true', help='Save predicted disparities')
# Output settings
parser.add_argument('--output_path',
    type=str, required=True, help='Path to save outputs')
# Hardware settings
parser.add_argument('--device',
    type=str, default=settings.DEVICE, help='Device to use: gpu, cpu')


args = parser.parse_args()

if __name__ == '__main__':

    args.stereo_method = args.stereo_method.lower()
    args.defense_method = args.defense_method.lower()
    args.device = args.device.lower()

    if args.device not in [settings.GPU, settings.CPU, settings.CUDA]:
        args.device = settings.CUDA

    args.device = settings.CUDA if args.device == settings.GPU else args.device

    if args.sr_level is not None:
        args.sr_d_x = args.sr_level
        args.sr_d_y = args.sr_level

    run(image0_path=args.image0_path,
        image1_path=args.image1_path,
        ground_truth_path=args.ground_truth_path,
        noise0_dirpath=args.noise0_dirpath,
        noise1_dirpath=args.noise1_dirpath,
        # Run settings
        n_height=args.n_height,
        n_width=args.n_width,
        n_sample_max=args.n_sample_max,
        # Stereo model settings
        stereo_method=args.stereo_method,
        stereo_model_restore_path=args.stereo_model_restore_path,
        # Defense settings
        defense_method=args.defense_method,
        sr_d_x=args.sr_d_x,
        sr_d_y=args.sr_d_y,
        sr_chunk_size=args.sr_chunk_size,
        sr_boundary=args.sr_boundary,
        n_sample_smoothing=args.n_sample_smoothing,
        sigma_smoothing=args.sigma_smoothing,
        evaluate_clean=not args.skip_clean,
        save_outputs=args.save_outputs,
        # Output settings
        output_path=args.output_path,
        # Hardware settings
        device=args.device)
