'''
Speed and memory of stochastic resonance (Appendix B and C, Tables 9 and 10).

For ImageNet ResNet-50 and translation radii d, reports: number of forward passes,
wall-clock time per image, SR forward time (the batched encoder pass only, excluding the
transformation / interpolation loops), peak inference memory at CIFAR (32x32) and
ImageNet (224x224) resolution, and peak memory of one adaptive-attack gradient step
through all SR branches.

Example:
    python classification/analysis/benchmark.py --levels 0 1 2 3 --split last --output_path outputs/analysis/benchmark
'''
import argparse, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import torch
import torch.nn.functional as F
import torchvision
from sr.core import make_transforms
from sr.utils import get_device, Logger, Timer
from classification.sr_models import staged_torchvision_resnet, DefendedClassifier


parser = argparse.ArgumentParser()
parser.add_argument('--levels', type=int, nargs='+', default=[0, 1, 2, 3])
parser.add_argument('--split', type=str, default='last', help='Last stage under SR (Table 9 uses the full encoder)')
parser.add_argument('--sizes', type=int, nargs='+', default=[32, 224])
parser.add_argument('--n_repeat', type=int, default=20)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
args = parser.parse_args()


def peak_memory(device, func):
    if device.type != 'cuda':
        func()
        return float('nan')
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    func()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated(device) / 2 ** 20


if __name__ == '__main__':

    device = get_device(args.device)
    log = Logger(args.output_path)

    model = torchvision.models.resnet50(weights=None)
    staged = staged_torchvision_resnet(model.eval()).to(device).eval()

    results = {}
    for level in args.levels:
        defended = DefendedClassifier(staged, 'sr', level=level, split=args.split).eval()
        transforms = make_transforms(level)
        row = {'n_forward': len(transforms)}

        x = torch.rand(1, 3, 224, 224, device=device)
        with torch.no_grad():
            for _ in range(3):
                defended(x)

            with Timer(device) as timer:
                for _ in range(args.n_repeat):
                    defended(x)
            row['wall_clock_s'] = timer.elapsed / args.n_repeat

            batch = torch.cat([g.apply(x) for g in transforms], dim=0)
            with Timer(device) as timer:
                for _ in range(args.n_repeat):
                    staged.encode(batch, defended.split)
            row['sr_forward_s'] = timer.elapsed / args.n_repeat

        for size in args.sizes:
            x = torch.rand(1, 3, size, size, device=device)
            with torch.no_grad():
                row['memory_mb_{}'.format(size)] = peak_memory(device, lambda: defended(x))

        x = torch.rand(1, 3, 224, 224, device=device, requires_grad=True)
        y = torch.zeros(1, dtype=torch.long, device=device)
        row['adaptive_attack_memory_mb_224'] = peak_memory(
            device, lambda: torch.autograd.grad(F.cross_entropy(defended(x), y), x))

        results[level] = row
        log('d={}  {}'.format(level, '  '.join('{}={:.4f}'.format(k, v) if isinstance(v, float)
                                              else '{}={}'.format(k, v) for k, v in row.items())))

    log.dump_json({'args': vars(args), 'device': str(device), 'results': results})
