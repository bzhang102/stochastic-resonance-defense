'''
Evaluates test-time defenses (stochastic resonance and smoothing baselines) against
adversarial perturbations precomputed by run_perturb_model.py.

D. Lao, Y. Zhang, H. E. Oskouie, Y. Wu, A. Wong, and S. Soatto.
Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles.
NeurIPS 2026. https://arxiv.org/abs/2510.03224
'''
import os, glob, json, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
import datasets, data_utils, eval_utils
import global_constants as settings
from log_utils import log
from stereo_model import StereoModel


def run(image0_path,
        image1_path,
        ground_truth_path,
        noise0_dirpath=None,
        noise1_dirpath=None,
        # Run settings
        n_height=settings.N_HEIGHT,
        n_width=settings.N_WIDTH,
        n_sample_max=-1,
        # Stereo model settings
        stereo_method=settings.STEREO_METHOD,
        stereo_model_restore_path=settings.STEREO_MODEL_RESTORE_PATH,
        # Defense settings
        defense_method='stochastic_resonance',
        sr_d_x=settings.SR_D_X,
        sr_d_y=settings.SR_D_Y,
        sr_chunk_size=settings.SR_CHUNK_SIZE,
        sr_boundary=settings.SR_BOUNDARY,
        n_sample_smoothing=settings.N_SAMPLE_SMOOTHING,
        sigma_smoothing=settings.SIGMA_SMOOTHING,
        evaluate_clean=True,
        save_outputs=False,
        # Output settings
        output_path=settings.OUTPUT_PATH,
        # Hardware settings
        device=settings.DEVICE):

    if device == settings.CUDA or device == settings.GPU:
        device = torch.device(settings.CUDA)
    else:
        device = torch.device(settings.CPU)

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    log_path = os.path.join(output_path, 'results.txt')

    torch.manual_seed(settings.RANDOM_SEED)
    np.random.seed(settings.RANDOM_SEED)

    if device.type == settings.CUDA:
        torch.cuda.manual_seed(settings.RANDOM_SEED)
        torch.backends.cudnn.deterministic = True

    # Read input paths
    image0_paths = data_utils.read_paths(image0_path)
    image1_paths = data_utils.read_paths(image1_path)
    ground_truth_paths = data_utils.read_paths(ground_truth_path)

    attacked = noise0_dirpath is not None and noise1_dirpath is not None

    if attacked:
        noise0_paths = sorted(glob.glob(os.path.join(noise0_dirpath, '*.npy')))
        noise1_paths = sorted(glob.glob(os.path.join(noise1_dirpath, '*.npy')))
        assert len(noise0_paths) == len(noise1_paths)
    else:
        evaluate_clean = True

    if n_sample_max > 0:
        image0_paths = image0_paths[:n_sample_max]
        image1_paths = image1_paths[:n_sample_max]
        ground_truth_paths = ground_truth_paths[:n_sample_max]

    n_sample = len(image0_paths)

    assert n_sample == len(image1_paths)
    assert n_sample == len(ground_truth_paths)

    if attacked:
        assert n_sample <= len(noise0_paths), \
            'Found {} perturbations for {} samples'.format(len(noise0_paths), n_sample)

    stereo_model = StereoModel(method=stereo_method, device=device)
    stereo_model.restore_model(stereo_model_restore_path)
    stereo_model.eval()

    dataloader = torch.utils.data.DataLoader(
        datasets.StereoDataset(
            image0_paths,
            image1_paths,
            ground_truth_paths,
            shape=(n_height, n_width)),
        batch_size=1,
        shuffle=False,
        num_workers=1,
        drop_last=False)

    log('Run settings:', log_path)
    log('n_height=%d  n_width=%d  n_sample=%d' % (n_height, n_width, n_sample), log_path)
    log('noise0_dirpath=%s' % noise0_dirpath, log_path)
    log('noise1_dirpath=%s' % noise1_dirpath, log_path)
    log('Stereo model settings:', log_path)
    log('stereo_method=%s' % stereo_method, log_path)
    log('stereo_model_restore_path=%s' % stereo_model_restore_path, log_path)
    log('Defense settings:', log_path)
    log('defense_method=%s' % defense_method, log_path)
    if defense_method == 'stochastic_resonance':
        log('sr_d_x=%d  sr_d_y=%d  n_translation=%d  sr_chunk_size=%d  sr_boundary=%s' %
            (sr_d_x, sr_d_y, (2 * sr_d_x + 1) * (2 * sr_d_y + 1), sr_chunk_size, sr_boundary),
            log_path)
    elif defense_method in ['randomized_smoothing', 'latent_smoothing']:
        log('n_sample_smoothing=%d  sigma_smoothing=%.4f' %
            (n_sample_smoothing, sigma_smoothing), log_path)
    log('Output settings:', log_path)
    log('output_path=%s' % output_path, log_path)
    log('Running...', log_path)

    # Settings to evaluate: (input, defended)
    conditions = []
    if evaluate_clean:
        conditions += [('clean', False), ('clean', True)]
    if attacked:
        conditions += [('attacked', False), ('attacked', True)]

    disparities = {condition: [] for condition in conditions}
    ground_truths = []
    time_defense = 0.0

    def configure(defended):
        if defended:
            stereo_model.set_defense(
                defense_method=defense_method,
                sr_d_x=sr_d_x,
                sr_d_y=sr_d_y,
                sr_chunk_size=sr_chunk_size,
                sr_boundary=sr_boundary,
                n_sample_smoothing=n_sample_smoothing,
                sigma_smoothing=sigma_smoothing)
        else:
            stereo_model.set_defense('none')

    with torch.no_grad():
        for idx, (image0, image1, ground_truth) in enumerate(dataloader):

            image0 = image0.to(device)
            image1 = image1.to(device)
            ground_truth = ground_truth.to(device)

            if len(image0.shape) == 4 and image0.shape[0] == 1:
                ground_truth = torch.unsqueeze(ground_truth, dim=0)

            inputs = {'clean': (image0, image1)}

            if attacked:
                noise0 = torch.from_numpy(np.transpose(np.load(noise0_paths[idx]), (2, 0, 1)))
                noise1 = torch.from_numpy(np.transpose(np.load(noise1_paths[idx]), (2, 0, 1)))
                noise0 = torch.unsqueeze(noise0, dim=0).to(device).float()
                noise1 = torch.unsqueeze(noise1, dim=0).to(device).float()

                if noise0.shape[2:4] != image0.shape[2:4]:
                    noise0 = torch.nn.functional.interpolate(
                        noise0, size=image0.shape[2:4], mode='bilinear')
                    noise1 = torch.nn.functional.interpolate(
                        noise1, size=image0.shape[2:4], mode='bilinear')

                inputs['attacked'] = (
                    torch.clamp(image0 + noise0, 0.0, 1.0),
                    torch.clamp(image1 + noise1, 0.0, 1.0))

            ground_truths.append(np.squeeze(ground_truth.cpu().numpy()))

            for condition in conditions:
                name, defended = condition
                configure(defended)

                time_start = time.time()
                disparity = stereo_model.forward(*inputs[name])
                if defended:
                    if device.type == settings.CUDA:
                        torch.cuda.synchronize()
                    time_defense += time.time() - time_start

                disparities[condition].append(np.squeeze(disparity.cpu().numpy()))

            log('Sample={:3}/{:3}  '.format(idx + 1, n_sample) + '  '.join([
                '{}{} MAE={:.4f}'.format(
                    name, '+defense' if defended else '',
                    _metrics([disparities[(name, defended)][-1]], ground_truths[-1:])['mae'])
                for (name, defended) in conditions]),
                log_path)

            if device.type == settings.CUDA:
                torch.cuda.empty_cache()

    configure(False)

    # Aggregate and report
    results = {
        condition: _metrics(disparities[condition], ground_truths)
        for condition in conditions
    }

    log('Results ({}):'.format(defense_method), log_path)
    log('{:<36}  {:>10}  {:>10}  {:>10}'.format('', 'MAE', 'RMSE', 'D1-Error'), log_path)

    for (name, defended) in conditions:
        result = results[(name, defended)]
        log('{:<36}  {:>10.4f}  {:>10.4f}  {:>10.4f}'.format(
            '{} ({})'.format(name, defense_method if defended else 'no defense'),
            result['mae'], result['rmse'], result['d1']),
            log_path)

    for name in ['clean', 'attacked']:
        if (name, True) not in results:
            continue
        before = results[(name, False)]
        after = results[(name, True)]
        log('{:<36}  {:>10.2f}  {:>10.2f}  {:>10.2f}'.format(
            'Error Reduced (%) ' + name,
            *[100.0 * (before[k] - after[k]) / max(before[k], 1e-8) for k in ['mae', 'rmse', 'd1']]),
            log_path)

    time_per_forward = time_defense / max(1, n_sample * len([c for c in conditions if c[1]]))

    with open(os.path.join(output_path, 'results.json'), 'w') as f:
        json.dump({
            'defense_method': defense_method,
            'sr_d_x': sr_d_x,
            'sr_d_y': sr_d_y,
            'sr_boundary': sr_boundary,
            'n_sample_smoothing': n_sample_smoothing,
            'sigma_smoothing': sigma_smoothing,
            'noise0_dirpath': noise0_dirpath,
            'n_sample': n_sample,
            'time_per_forward': time_per_forward,
            'results': {
                '{}_{}'.format(name, 'defense' if defended else 'none'): result
                for (name, defended), result in results.items()
            }
        }, f, indent=2)

    log('Defense time per forward: {:.3f}s'.format(
        time_per_forward),
        log_path)

    if save_outputs:
        for (name, defended), outputs in disparities.items():
            dirpath = os.path.join(
                output_path, 'disparity_{}_{}'.format(name, defense_method if defended else 'none'))
            if not os.path.exists(dirpath):
                os.makedirs(dirpath)
            for idx, disparity in enumerate(outputs):
                np.save(os.path.join(dirpath, '{:05d}.npy'.format(idx)), disparity)

        log('Stored disparities into {}'.format(output_path), log_path)

    return results


def _metrics(disparities, ground_truths):
    '''
    Computes mean MAE, RMSE and D1-error (%) over samples with valid ground truth
    '''

    mae, rmse, d1 = [], [], []

    for disparity, ground_truth in zip(disparities, ground_truths):
        mask = np.logical_and(ground_truth > 0.0, ~np.isnan(ground_truth))

        mae.append(eval_utils.mean_abs_err(disparity[mask], ground_truth[mask]))
        rmse.append(eval_utils.root_mean_sq_err(disparity[mask], ground_truth[mask]))
        d1.append(100.0 * eval_utils.d1_error(disparity[mask], ground_truth[mask]))

    return {
        'mae': float(np.mean(mae)),
        'rmse': float(np.mean(rmse)),
        'd1': float(np.mean(d1))
    }
