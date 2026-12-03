'''
CIFAR-10-C with stochastic resonance (Section 4.1, "Real-world corruptions").

Uses a CIFAR ResNet-50 with SR through Residual Block 2 (the best configuration of
Table 12). Reports accuracy per corruption (averaged over severities) and the percentage
of the accuracy lost to the corruption that SR recovers: (SR - base) / (clean - base).

Expects the standard CIFAR-10-C release: <cifar10c_dir>/<corruption>.npy (50000 x 32 x 32 x 3,
severities 1..5 stacked) and <cifar10c_dir>/labels.npy.

Example:
    python classification/run_cifar10c.py --checkpoint checkpoints/cifar10/resnet50.pth \
        --cifar10c_dir data/CIFAR-10-C --sr_levels 3 --output_path outputs/cifar10c/resnet50
'''
import argparse, glob, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
from sr import add_sr_arguments
from sr.utils import set_seed, get_device, Logger
from classification.common import cifar10_loader
from classification.sr_models import build_cifar_model, DefendedClassifier


parser = argparse.ArgumentParser()
parser.add_argument('--arch', type=str, default='resnet50', choices=['resnet18', 'resnet50', 'wrn34'])
parser.add_argument('--checkpoint', type=str, required=True)
parser.add_argument('--data_dir', type=str, default='data/cifar10')
parser.add_argument('--cifar10c_dir', type=str, required=True)
parser.add_argument('--corruptions', type=str, nargs='*', default=None, help='Default: every .npy except labels')
parser.add_argument('--severities', type=int, nargs='+', default=[1, 2, 3, 4, 5])
parser.add_argument('--split', type=str, default='layer2')
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
add_sr_arguments(parser, default_level=3)
args = parser.parse_args()


def accuracy(model, x_all, y_all, device):
    correct = 0
    with torch.no_grad():
        for start in range(0, len(x_all), args.batch_size):
            x = x_all[start:start + args.batch_size].to(device)
            y = y_all[start:start + args.batch_size].to(device)
            correct += (model(x).argmax(1) == y).sum().item()
    return 100.0 * correct / len(x_all)


if __name__ == '__main__':

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)
    log('Arguments: {}'.format(vars(args)))

    staged = build_cifar_model(args.arch, args.checkpoint).to(device).eval()
    models = {'no_defense': staged}
    for level in args.sr_levels:
        if level > 0:
            models['sr_d{}'.format(level)] = DefendedClassifier(
                staged, 'sr', level=level, split=args.split, family=args.sr_family,
                rotation_step=args.sr_rotation_step, fill=args.sr_fill,
                aggregation=args.sr_aggregation, chunk_size=args.sr_chunk_size).eval()

    # Clean accuracy
    clean_x, clean_y = [], []
    for x, y in cifar10_loader(args.data_dir, batch_size=1000):
        clean_x.append(x)
        clean_y.append(y)
    clean_x, clean_y = torch.cat(clean_x), torch.cat(clean_y)
    clean = {name: accuracy(model, clean_x, clean_y, device) for name, model in models.items()}
    log('Clean: ' + '  '.join('{}={:.2f}'.format(k, v) for k, v in clean.items()))

    corruptions = args.corruptions or sorted(
        os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.cifar10c_dir, '*.npy'))
        if not p.endswith('labels.npy'))
    labels = torch.from_numpy(np.load(os.path.join(args.cifar10c_dir, 'labels.npy'))).long()

    results = {}
    for corruption in corruptions:
        data = np.load(os.path.join(args.cifar10c_dir, corruption + '.npy'))
        accs = {name: [] for name in models}
        for severity in args.severities:
            sl = slice((severity - 1) * 10000, severity * 10000)
            x = torch.from_numpy(data[sl]).permute(0, 3, 1, 2).float() / 255.0
            for name, model in models.items():
                accs[name].append(accuracy(model, x, labels[sl], device))

        results[corruption] = {name: float(np.mean(v)) for name, v in accs.items()}
        base = results[corruption]['no_defense']
        log('{:<20} '.format(corruption) + '  '.join(
            '{}={:.2f}{}'.format(name, acc, '' if name == 'no_defense' else ' (recovered {:.1f}%)'.format(
                100.0 * (acc - base) / max(clean['no_defense'] - base, 1e-8)))
            for name, acc in results[corruption].items()))

    log('')
    for name in models:
        if name == 'no_defense':
            continue
        recovered = [
            100.0 * (r[name] - r['no_defense']) / max(clean['no_defense'] - r['no_defense'], 1e-8)
            for r in results.values()]
        log('{}: mean recovered accuracy {:.1f}% over {} corruptions'.format(name, np.mean(recovered), len(recovered)))

    log.dump_json({'args': vars(args), 'clean': clean, 'results': results})
