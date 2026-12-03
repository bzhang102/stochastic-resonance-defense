'''
Optical flow: stochastic resonance on RAFT under adversarial attacks (Section 4.2, Appendix K,
Figures 4 and 5) and adverse weather.

Setup (Appendix K): the perturbation is applied to the first frame only and maximizes the
end-point error (EPE) w.r.t. the ground truth flow; DAVIS has no ground truth, so the
prediction of the undefended model on clean frames is used as surrogate ground truth.
eps = 10/256, PGD with 10 steps and step size 2.5 * eps / 10, and FGSM.

SR is applied to RAFT's feature encoder only (both frames), adding no overhead to the
correlation / update modules. The output-space ensemble baseline applies the same
translations to both frames, predicts flow, translates the flow back, and averages.

Example:
    python optical_flow/run_raft.py --davis_root data/DAVIS --attacks pgd fgsm \
        --sr_levels 1 2 3 --output_ensemble --output_path outputs/flow/davis
    # adverse weather (frames perturbed externally, e.g. with Distracting Downpour):
    python optical_flow/run_raft.py --davis_root data/DAVIS --attacks none \
        --perturbed_root data/DAVIS_snow --sr_levels 1 2 3 --output_path outputs/flow/snow
'''
import argparse, glob, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sr import attacks, add_sr_arguments, sr_from_args
from sr.core import OutputEnsemble, make_transforms, install_wrapper, remove_wrapper
from sr.utils import set_seed, get_device, Logger, error_reduced


parser = argparse.ArgumentParser()
parser.add_argument('--davis_root', type=str, required=True,
    help='DAVIS root containing JPEGImages/<resolution>/<sequence>/*.jpg')
parser.add_argument('--resolution', type=str, default='480p')
parser.add_argument('--sequences', type=str, nargs='*', default=None, help='Default: all sequences')
parser.add_argument('--frame_stride', type=int, default=1, help='Use every k-th consecutive pair')
parser.add_argument('--max_pairs_per_sequence', type=int, default=-1)
parser.add_argument('--size', type=int, nargs=2, default=[480, 856], help='Resize (H, W), divisible by 8')
parser.add_argument('--model', type=str, default='raft_large', choices=['raft_large', 'raft_small'])
parser.add_argument('--num_flow_updates', type=int, default=12)
parser.add_argument('--attacks', type=str, nargs='+', default=['pgd', 'fgsm'], help='pgd, fgsm, none')
parser.add_argument('--epsilon', type=float, default=10.0 / 256.0)
parser.add_argument('--n_step', type=int, default=10)
parser.add_argument('--adaptive', action='store_true', help='Craft attacks through the SR model')
parser.add_argument('--output_ensemble', action='store_true', help='Also evaluate the output-space ensemble baseline')
parser.add_argument('--perturbed_root', type=str, default=None,
    help='Root with the same layout as davis_root holding externally perturbed first frames (e.g. weather)')
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
add_sr_arguments(parser, default_level=1)
args = parser.parse_args()


class FlowModel(torch.nn.Module):
    '''
    RAFT on [0, 1] images; returns the final flow N x 2 x H x W
    '''

    def __init__(self, raft, num_flow_updates):
        super(FlowModel, self).__init__()
        self.raft = raft
        self.num_flow_updates = num_flow_updates

    def forward(self, image1, image2):
        flows = self.raft(2.0 * image1 - 1.0, 2.0 * image2 - 1.0, num_flow_updates=self.num_flow_updates)
        return flows[-1]


def epe(flow, reference):
    return torch.norm(flow - reference, dim=1).mean().item()


def load_image(path, size):
    image = Image.open(path).convert('RGB').resize((size[1], size[0]), Image.BILINEAR)
    return torch.from_numpy(np.asarray(image, np.float32) / 255.0).permute(2, 0, 1)


def frame_pairs():
    root = os.path.join(args.davis_root, 'JPEGImages', args.resolution)
    sequences = args.sequences or sorted(os.listdir(root))
    for sequence in sequences:
        frames = sorted(glob.glob(os.path.join(root, sequence, '*.jpg')))
        pairs = list(zip(frames[:-1], frames[1:]))[::args.frame_stride]
        if args.max_pairs_per_sequence > 0:
            pairs = pairs[:args.max_pairs_per_sequence]
        for pair in pairs:
            yield sequence, pair


if __name__ == '__main__':

    import torchvision.models.optical_flow as of

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)
    log('Arguments: {}'.format(vars(args)))

    raft = of.raft_large(weights=of.Raft_Large_Weights.DEFAULT) if args.model == 'raft_large' \
        else of.raft_small(weights=of.Raft_Small_Weights.DEFAULT)
    flow_model = FlowModel(raft.eval(), args.num_flow_updates).to(device).eval()

    def set_sr(level):
        remove_wrapper(raft, 'feature_encoder')
        if level > 0:
            install_wrapper(raft, 'feature_encoder', lambda encoder: sr_from_args(encoder, args, level))

    methods = ['no_defense'] + ['sr_d{}'.format(level) for level in args.sr_levels if level > 0]
    if args.output_ensemble:
        methods += ['output_ensemble_d{}'.format(level) for level in args.sr_levels if level > 0]

    def predict(method, image1, image2):
        if method == 'no_defense':
            set_sr(0)
            return flow_model(image1, image2)
        level = int(method.rsplit('_d', 1)[1])
        if method.startswith('sr_'):
            set_sr(level)
            return flow_model(image1, image2)
        set_sr(0)
        return OutputEnsemble(flow_model, make_transforms(level), align_output=True, fill=args.sr_fill)(image1, image2)

    attacks_used = [a for a in args.attacks if a != 'none']
    inputs = attacks_used + (['external'] if args.perturbed_root else [])
    sums = {(m, a): 0.0 for m in methods for a in ['clean'] + inputs}
    count = 0

    for sequence, (path1, path2) in frame_pairs():
        image1 = load_image(path1, args.size).unsqueeze(0).to(device)
        image2 = load_image(path2, args.size).unsqueeze(0).to(device)

        with torch.no_grad():
            set_sr(0)
            reference = flow_model(image1, image2)  # surrogate ground truth

        def craft(attack, predictor):
            loss_fn = lambda x, step: torch.norm(predictor(x, image2) - reference, dim=1).mean()
            # The EPE against the clean prediction is minimal (zero) at the clean frame, where its
            # gradient vanishes: take the first gradient at a point 0.1% of epsilon away
            return attacks.run_attack(attack, loss_fn, image1, args.epsilon,
                                      alpha=2.5 * args.epsilon / args.n_step, n_step=args.n_step,
                                      init_noise=1e-3 * args.epsilon)

        # Crafted against the undefended model (used by every method unless adaptive)
        set_sr(0)
        adv = {attack: craft(attack, flow_model) for attack in attacks_used}

        if args.perturbed_root:
            relative = os.path.relpath(path1, args.davis_root)
            adv['external'] = load_image(os.path.join(args.perturbed_root, relative), args.size).unsqueeze(0).to(device)

        for method in methods:
            for name in ['clean'] + inputs:
                if name == 'clean':
                    x1 = image1
                elif args.adaptive and name != 'external' and method != 'no_defense':
                    x1 = craft(name, lambda a, b: predict(method, a, b))
                else:
                    x1 = adv[name]

                with torch.no_grad():
                    sums[(method, name)] += epe(predict(method, x1, image2), reference)

        count += 1
        log('{:5d} {}/{}  '.format(count, sequence, os.path.basename(path1)) + '  '.join(
            '{}:{}={:.3f}'.format(m, a, sums[(m, a)] / count) for m in methods for a in inputs))

    set_sr(0)

    log('')
    columns = ['clean'] + inputs
    log('EPE w.r.t. clean undefended prediction ({} pairs):'.format(count))
    log('{:<26}'.format('Method') + ''.join('{:>12}'.format(c) for c in columns))
    results = {}
    for method in methods:
        results[method] = {c: sums[(method, c)] / max(count, 1) for c in columns}
        log('{:<26}'.format(method) + ''.join('{:>12.4f}'.format(results[method][c]) for c in columns))

    for method in methods[1:]:
        log('{:<26}'.format('EPE reduced (%) ' + method) + ''.join('{:>12.2f}'.format(
            error_reduced(results['no_defense'][c], results[method][c])) for c in columns[1:]))

    log.dump_json({'args': vars(args), 'n_pair': count, 'results': results})
