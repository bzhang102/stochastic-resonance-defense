'''
CIFAR-10 robustness with stochastic resonance (Table 1, Figure 2, Table 11, Appendix L, M).

Example (Table 1, AT ResNet-18, non-adaptive and worst-case):
    python classification/run_cifar10.py --arch resnet18 --checkpoint checkpoints/cifar10/at_resnet18.pth \
        --sr_levels 1 --attacks fgsm pgd20 pgd100 cw autoattack --output_path outputs/cifar10/at_resnet18
    python classification/run_cifar10.py ... --adaptive --attacks fgsm pgd20 pgd100 cw
'''
import argparse, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sr import add_sr_arguments
from sr.utils import set_seed, get_device, Logger
from classification.common import (
    cifar_attack_settings, evaluate_defenses, format_table, cifar10_loader, tensor_loader)
from classification.sr_models import build_cifar_model, DefendedClassifier, default_split


parser = argparse.ArgumentParser()
parser.add_argument('--arch', type=str, default='resnet18', choices=['resnet18', 'resnet50', 'wrn34'])
parser.add_argument('--checkpoint', type=str, required=True, help='AT / TRADES / MART / standard checkpoint')
parser.add_argument('--data_dir', type=str, default='data/cifar10')
parser.add_argument('--attacks', type=str, nargs='*', default=['fgsm', 'pgd20', 'pgd100', 'cw'],
    help='Subset of: fgsm pgd20 pgd100 cw autoattack (empty for clean accuracy only)')
parser.add_argument('--epsilon', type=float, default=8.0 / 255.0)
parser.add_argument('--adaptive', action='store_true',
    help='Worst-case adversary: craft attacks through every SR forward pass')
parser.add_argument('--defense', type=str, default='sr', choices=['sr', 'sr_reference', 'output_ensemble'],
    help='sr: the method as described in the paper; sr_reference: exact port of the code used for Table 1')
parser.add_argument('--split', type=str, default=None,
    help='Last stage run under SR (default: before the final linear layer)')
parser.add_argument('--feature_noise_sigma', type=float, default=0.0,
    help='Feature-space stochastic defense: noise at the split point (Appendix L)')
parser.add_argument('--evaluate_feature_noise_only', action='store_true',
    help='Also evaluate the feature-noise defense alone (no SR) when --feature_noise_sigma > 0')
parser.add_argument('--adv_inputs', type=str, default=None,
    help='Precomputed adversarial examples (torch.save({"x", "y"})) in test-set order, e.g. from a '
         'feature-space attack (Appendix L)')
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--n_sample_max', type=int, default=-1)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
add_sr_arguments(parser, default_level=1)
args = parser.parse_args()


if __name__ == '__main__':

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)
    log('Arguments: {}'.format(vars(args)))

    split = args.split or default_split(args.arch)
    staged = build_cifar_model(args.arch, args.checkpoint).to(device).eval()

    defended = {}
    for level in args.sr_levels:
        if level == 0:
            continue
        name = '{}_d{}'.format(args.defense, level)
        if args.sr_family == 'rotation':
            name += '_rotation'
        defended[name] = DefendedClassifier(
            staged, defense=args.defense, level=level, split=split,
            family=args.sr_family, rotation_step=args.sr_rotation_step,
            fill=args.sr_fill, aggregation=args.sr_aggregation, chunk_size=args.sr_chunk_size, align=args.sr_align,
            feature_noise_sigma=args.feature_noise_sigma).eval()

    if args.feature_noise_sigma > 0 and args.evaluate_feature_noise_only:
        defended['feature_noise_only'] = DefendedClassifier(
            staged, defense='none', split=split, feature_noise_sigma=args.feature_noise_sigma).eval()

    settings = cifar_attack_settings(args.epsilon)
    attack_settings = {name: settings[name] for name in args.attacks}

    loader = cifar10_loader(args.data_dir, batch_size=args.batch_size)
    adv_loader = tensor_loader(args.adv_inputs, args.batch_size) if args.adv_inputs else None

    log('Split: {}  defense: {}  levels: {}  adaptive: {}'.format(
        split, args.defense, args.sr_levels, args.adaptive))

    results = evaluate_defenses(
        staged, defended, loader, attack_settings, device,
        adaptive=args.adaptive, log=log, n_sample_max=args.n_sample_max, adv_loader=adv_loader)

    log('')
    log('Results (top-1 accuracy %, {} samples, {}):'.format(
        results['n_sample'], 'adaptive / worst-case' if args.adaptive else 'non-adaptive'))
    columns = ['natural'] + list(attack_settings.keys()) + \
        (['ensemble'] if len(attack_settings) > 1 else []) + (['external'] if adv_loader else [])
    format_table(results, columns, log=log)

    log.dump_json({'args': vars(args), 'split': split, 'results': results})
