'''
Decorrelation of aligned perturbation responses across translations (Appendix A, Table 7).

ViT-S on ImageNet is attacked with an adaptive PGD-100 that differentiates through all SR
translations. For every layer (patch projection, block_00..block_11), the aligned
perturbation terms
    v_i = A_{g_i}( phi(g_i x_adv) ) - A_{g_i}( phi(g_i x) )
are computed and their mean pairwise Pearson correlation (over i != j) is reported.

Example:
    python classification/analysis/perturbation_correlation.py --imagenet_val data/imagenet/val \
        --level 1 --output_path outputs/analysis/correlation
'''
import argparse, itertools, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import torch
import torch.nn.functional as F
import torchvision
from sr import attacks
from sr.core import make_transforms, aligned_members
from sr.utils import set_seed, get_device, Logger
from classification.imagenet_models import build_imagenet_model
from classification.sr_models import DefendedClassifier


parser = argparse.ArgumentParser()
parser.add_argument('--arch', type=str, default='vit_small_patch16_224.augreg_in21k_ft_in1k')
parser.add_argument('--imagenet_val', type=str, required=True)
parser.add_argument('--level', type=int, default=1)
parser.add_argument('--epsilon', type=float, default=8.0, help='Units of 1/255')
parser.add_argument('--n_step', type=int, default=100)
parser.add_argument('--n_sample_max', type=int, default=256)
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
args = parser.parse_args()


def mean_pairwise_correlation(members):
    '''
    members: list of N x ... tensors; returns per-sample mean Pearson correlation over pairs
    '''

    flat = [m.flatten(1) - m.flatten(1).mean(dim=1, keepdim=True) for m in members]
    values = [F.cosine_similarity(a, b, dim=1) for a, b in itertools.combinations(flat, 2)]
    return torch.stack(values).mean(dim=0)


if __name__ == '__main__':

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)

    staged, transform = build_imagenet_model(args.arch)
    staged = staged.to(device).eval()
    defended = DefendedClassifier(staged, 'sr', level=args.level, split='last').eval()
    transforms = make_transforms(args.level)

    dataset = torchvision.datasets.ImageFolder(args.imagenet_val, transform=transform)
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:args.n_sample_max].tolist()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=args.batch_size)

    layers = staged.stage_names
    sums = {layer: 0.0 for layer in layers}
    count = 0
    epsilon = args.epsilon / 255.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # Adaptive PGD through every SR forward pass
        x_adv = attacks.pgd(attacks.cross_entropy_loss(defended, y), x, epsilon,
                            2.5 * epsilon / args.n_step, args.n_step)

        with torch.no_grad():
            for layer in layers:
                encoder = lambda z: staged.encode(z, layer)
                clean = aligned_members(encoder, x, transforms)
                adv = aligned_members(encoder, x_adv, transforms)
                terms = [a - c for a, c in zip(adv, clean)]
                sums[layer] += mean_pairwise_correlation(terms).sum().item()

        count += x.shape[0]
        log('Processed {} images'.format(count))

    log('')
    log('{:<12}{:>18}'.format('Layer', 'Mean Correlation'))
    results = {}
    for layer in layers:
        results[layer] = sums[layer] / count
        log('{:<12}{:>18.4f}'.format('conv_proj' if layer == 'embed' else layer, results[layer]))

    log.dump_json({'args': vars(args), 'results': results})
