'''
Monocular depth on NYU-V2 with DINOv2 ViT-B/14 and ViT-L/14 under PGD (Appendix I, Table 5).

PGD: eps = 8/255, alpha = 2/255, 10 iterations, maximizing the L1 error between predicted
and ground-truth depth. SR aggregates the DINOv2 features (patch map and CLS token) feeding
the pretrained linear depth head. Error reduced = recovery toward the clean error.

Data: a list file with one "<rgb_path> <depth_path>" pair per line; depth as .npy (meters)
or 16-bit .png (divided by --depth_png_scale, e.g. 1000 for millimeters).

Example:
    python depth/run_nyu.py --nyu_list data/nyu/val_list.txt --backbone dinov2_vitb14 \
        --sr_levels 1 2 3 --output_path outputs/depth/vitb14
'''
import argparse, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
from PIL import Image
from sr import attacks, add_sr_arguments, sr_from_args
from sr.utils import set_seed, get_device, Logger, error_reduced, IMAGENET_STD
from depth.dinov2_depth import DinoV2Depth


parser = argparse.ArgumentParser()
parser.add_argument('--nyu_list', type=str, required=True)
parser.add_argument('--backbone', type=str, default='dinov2_vitb14', choices=['dinov2_vitb14', 'dinov2_vitl14'])
parser.add_argument('--head_path', type=str, default=None, help='Local NYU linear head (default: download)')
parser.add_argument('--max_depth', type=float, default=10.0)
parser.add_argument('--min_eval_depth', type=float, default=1e-3)
parser.add_argument('--eigen_crop', action='store_true', help='Evaluate inside the Eigen crop (480x640 inputs)')
parser.add_argument('--depth_png_scale', type=float, default=1000.0)
parser.add_argument('--epsilon', type=float, default=8.0 / 255.0)
parser.add_argument('--alpha', type=float, default=2.0 / 255.0)
parser.add_argument('--attack_space', type=str, default='pixel', choices=['pixel', 'normalized', 'raw255'],
    help='Budget in [0, 1] pixels (clipped), ImageNet-normalized input units (unclipped), or 0-255 pixel units (clipped)')
parser.add_argument('--random_start', action='store_true')
parser.add_argument('--n_step', type=int, default=10)
parser.add_argument('--adaptive', action='store_true')
parser.add_argument('--n_sample_max', type=int, default=-1)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
add_sr_arguments(parser, default_level=1)
args = parser.parse_args()


METRICS = ['rmse', 'rmse_log', 'abs_rel', 'sq_rel']


def load_pair(rgb_path, depth_path):
    image = np.asarray(Image.open(rgb_path).convert('RGB'), np.float32) / 255.0
    if depth_path.endswith('.npy'):
        depth = np.load(depth_path).astype(np.float32)
    else:
        depth = np.asarray(Image.open(depth_path), np.float32) / args.depth_png_scale
    return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(depth)


def valid_mask(gt):
    mask = (gt > args.min_eval_depth) & (gt < args.max_depth)
    if args.eigen_crop:
        crop = torch.zeros_like(mask)
        crop[..., 45:471, 41:601] = True
        mask &= crop
    return mask


def metrics(pred, gt, mask):
    p, g = pred[mask].clamp(min=1e-3), gt[mask]
    return {
        'rmse': torch.sqrt(((p - g) ** 2).mean()).item(),
        'rmse_log': torch.sqrt(((torch.log(p) - torch.log(g)) ** 2).mean()).item(),
        'abs_rel': ((p - g).abs() / g).mean().item(),
        'sq_rel': (((p - g) ** 2) / g).mean().item(),
    }


if __name__ == '__main__':

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)
    log('Arguments: {}'.format(vars(args)))

    model = DinoV2Depth(args.backbone, args.head_path, args.max_depth).to(device).eval()

    def set_level(level):
        model.encoder_wrapper = None if level == 0 else (lambda encoder: sr_from_args(encoder, args, level))

    with open(args.nyu_list) as f:
        pairs = [line.split() for line in f if line.strip()]
    if args.n_sample_max > 0:
        pairs = pairs[:args.n_sample_max]

    levels = [0] + [level for level in args.sr_levels if level > 0]
    rows = ['clean'] + ['attacked_d{}'.format(level) for level in levels]
    sums = {row: {m: 0.0 for m in METRICS} for row in rows}

    epsilon, alpha, clip_min, clip_max = attacks.attack_budget(
        args.epsilon, args.alpha, args.attack_space, IMAGENET_STD, device)

    for index, (rgb_path, depth_path) in enumerate(pairs):
        image, gt = load_pair(rgb_path, depth_path)
        x = image.unsqueeze(0).to(device)
        gt = gt.unsqueeze(0).unsqueeze(0).to(device)
        mask = valid_mask(gt)

        def l1_loss(level):
            def loss_fn(z, step):
                set_level(level)
                return (model(z) - gt)[mask].abs().mean()
            return loss_fn

        pgd = lambda loss_fn: attacks.pgd(loss_fn, x, epsilon, alpha, args.n_step, random_start=args.random_start,
                                          clip_min=clip_min, clip_max=clip_max)
        base_adv = pgd(l1_loss(0))

        with torch.no_grad():
            set_level(0)
            for m, v in metrics(model(x), gt, mask).items():
                sums['clean'][m] += v

        for level in levels:
            x_adv = pgd(l1_loss(level)) if args.adaptive and level > 0 else base_adv
            with torch.no_grad():
                set_level(level)
                for m, v in metrics(model(x_adv), gt, mask).items():
                    sums['attacked_d{}'.format(level)][m] += v

        set_level(0)
        n = index + 1
        log('{:4d}/{}  '.format(n, len(pairs)) + '  '.join(
            '{}: rmse={:.3f} sq_rel={:.3f}'.format(r, sums[r]['rmse'] / n, sums[r]['sq_rel'] / n) for r in rows))

    n = len(pairs)
    results = {row: {m: sums[row][m] / n for m in METRICS} for row in rows}

    log('')
    log('{:<22}'.format('Method') + ''.join('{:>10}'.format(m) for m in METRICS))
    names = {'clean': 'Clean', 'attacked_d0': 'No Defense'}
    for row in rows:
        label = names[row] if row in names else 'Ours ({})'.format(row.split('_')[1])
        log('{:<22}'.format(label) +
            ''.join('{:>10.3f}'.format(results[row][m]) for m in METRICS))
    for level in levels[1:]:
        row = 'attacked_d{}'.format(level)
        log('{:<22}'.format('Error Reduced (%) d{}'.format(level)) + ''.join('{:>10.1f}'.format(
            error_reduced(results['attacked_d0'][m], results[row][m], clean=results['clean'][m])) for m in METRICS))

    log.dump_json({'args': vars(args), 'n_image': n, 'results': results})
