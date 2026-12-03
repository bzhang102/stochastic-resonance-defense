'''
ImageNet robustness with stochastic resonance.

    Table 2  : ViT-S, PGD at eps in {8, 4, 2, 1}/255, levels d = 1, 2, 3
    Table 12 : ResNet-50 layer-wise ablation (--split stem / layer1 / layer2 / layer3)
    Table 13 : translations vs rotations (--sr_family rotation)
    Table 9 / 11 : clean accuracy, timing

Example:
    python classification/run_imagenet.py --arch vit_small_patch16_224.augreg_in21k_ft_in1k \
        --imagenet_val data/imagenet/val --epsilons 8 4 2 1 --sr_levels 1 2 3 \
        --output_path outputs/imagenet/vit_s
    python classification/run_imagenet.py --arch tv_resnet50 --split layer2 ...
'''
import argparse, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torchvision
from sr import add_sr_arguments
from sr.utils import set_seed, get_device, Logger
from classification.common import generic_attack_settings, evaluate_defenses, format_table
from classification.sr_models import DefendedClassifier, default_split
from classification.imagenet_models import build_imagenet_model


parser = argparse.ArgumentParser()
parser.add_argument('--arch', type=str, default='vit_small_patch16_224.augreg_in21k_ft_in1k',
    help='tv_resnet50 (torchvision IMAGENET1K_V1) or a timm ViT name')
parser.add_argument('--checkpoint', type=str, default=None, help='Optional weights overriding the pretrained ones')
parser.add_argument('--imagenet_val', type=str, required=True, help='ImageNet validation set in ImageFolder layout')
parser.add_argument('--attack', type=str, default='pgd10', help='fgsm, pgd<k> (e.g. pgd10), autoattack')
parser.add_argument('--epsilons', type=float, nargs='+', default=[8, 4, 2, 1], help='Budgets in units of 1/255')
parser.add_argument('--alpha_ratio', type=float, default=2.5, help='PGD step = alpha_ratio * eps / steps')
parser.add_argument('--adaptive', action='store_true', help='Craft attacks through the SR model')
parser.add_argument('--defense', type=str, default='sr', choices=['sr', 'output_ensemble'])
parser.add_argument('--split', type=str, default=None,
    help='Last stage under SR: stem, layer1..layer4 for ResNet-50; embed, block_00.. for ViT')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--n_sample_max', type=int, default=5000, help='-1 for the full validation set')
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
add_sr_arguments(parser, default_level=1)
args = parser.parse_args()


if __name__ == '__main__':

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)
    log('Arguments: {}'.format(vars(args)))

    staged, transform = build_imagenet_model(args.arch, args.checkpoint)
    staged = staged.to(device).eval()
    split = args.split or default_split(args.arch)

    defended = {}
    for level in args.sr_levels:
        if level == 0:
            continue
        name = '{}_d{}{}'.format(args.defense, level, '_rotation' if args.sr_family == 'rotation' else '')
        defended[name] = DefendedClassifier(
            staged, defense=args.defense, level=level, split=split,
            family=args.sr_family, rotation_step=args.sr_rotation_step,
            fill=args.sr_fill, aggregation=args.sr_aggregation, chunk_size=args.sr_chunk_size).eval()

    dataset = torchvision.datasets.ImageFolder(args.imagenet_val, transform=transform)
    if args.n_sample_max > 0 and args.n_sample_max < len(dataset):
        # Fixed, class-balanced-in-expectation subset
        generator = torch.Generator().manual_seed(0)
        indices = torch.randperm(len(dataset), generator=generator)[:args.n_sample_max].tolist()
        dataset = torch.utils.data.Subset(dataset, indices)

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    all_results = {}
    for epsilon in args.epsilons:
        eps = epsilon / 255.0
        attack_name = '{}_eps{:g}'.format(args.attack, epsilon)
        setting = generic_attack_settings(args.attack, eps)
        if setting['kind'] == 'pgd':
            setting['alpha'] = args.alpha_ratio * eps / setting['n_step']

        log('')
        log('== {}  split={}  adaptive={} =='.format(attack_name, split, args.adaptive))
        results = evaluate_defenses(
            staged, defended, loader, {attack_name: setting}, device,
            adaptive=args.adaptive, ks=(1, 5), log=log)

        for k in ['1', '5']:
            log('Top-{} accuracy (%):'.format(k))
            format_table(results, ['natural', attack_name], k=k, log=log)
        all_results[attack_name] = results

    log.dump_json({'args': vars(args), 'split': split, 'results': all_results})
