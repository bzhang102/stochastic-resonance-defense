'''
Distance between adversarial and clean DINO embeddings vs translation radius (Appendix A, Table 8).

A PGD attack maximizes the L1 distance between the DINO ViT-S/16 embeddings of the
perturbed and clean image (crafted on the undefended encoder). The L1 distance between
SR embeddings of the adversarial and clean images is then reported for d = 0..4.
The embedding is the last-layer patch-token map; the distance is the per-token L1 norm
averaged over tokens (also reported: mean absolute difference per element).

Example:
    python classification/analysis/dino_embedding_distance.py --image_dir data/imagenet/val \
        --levels 0 1 2 3 4 --output_path outputs/analysis/dino_l1
'''
import argparse, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import torch
import torchvision
import torchvision.transforms as T
from sr import attacks
from sr.core import StochasticResonance, make_transforms
from sr.utils import set_seed, get_device, Logger, Normalize, IMAGENET_MEAN, IMAGENET_STD


parser = argparse.ArgumentParser()
parser.add_argument('--image_dir', type=str, required=True, help='ImageFolder directory (e.g. ImageNet val)')
parser.add_argument('--hub_model', type=str, default='dino_vits16', help='facebookresearch/dino hub entry')
parser.add_argument('--levels', type=int, nargs='+', default=[0, 1, 2, 3, 4])
parser.add_argument('--epsilon', type=float, default=8.0, help='Units of 1/255')
parser.add_argument('--n_step', type=int, default=10)
parser.add_argument('--n_sample_max', type=int, default=500)
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
args = parser.parse_args()


class DinoEncoder(torch.nn.Module):
    '''
    Returns (patch-token map N x C x h x w, CLS token N x C) from the last layer
    '''

    def __init__(self, model):
        super(DinoEncoder, self).__init__()
        self.model = model
        self.normalize = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.patch_size = model.patch_embed.patch_size

    def forward(self, x):
        n_batch, _, height, width = x.shape
        tokens = self.model.prepare_tokens(self.normalize(x))
        for block in self.model.blocks:
            tokens = block(tokens)
        tokens = self.model.norm(tokens)
        h, w = height // self.patch_size, width // self.patch_size
        feature_map = tokens[:, 1:].transpose(1, 2).reshape(n_batch, -1, h, w)
        return feature_map, tokens[:, 0]


if __name__ == '__main__':

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)

    model = torch.hub.load('facebookresearch/dino:main', args.hub_model).eval()
    encoder = DinoEncoder(model).to(device).eval()

    dataset = torchvision.datasets.ImageFolder(
        args.image_dir, transform=T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()]))
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:args.n_sample_max].tolist()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=args.batch_size)

    epsilon = args.epsilon / 255.0
    sums = {level: {'l1_per_token': 0.0, 'mean_abs': 0.0} for level in args.levels}
    count = 0

    for x, _ in loader:
        x = x.to(device)
        with torch.no_grad():
            target = encoder(x)[0]

        def loss_fn(z, step):
            return (encoder(z)[0] - target).abs().sum()

        x_adv = attacks.pgd(loss_fn, x, epsilon, 2.5 * epsilon / args.n_step, args.n_step)

        with torch.no_grad():
            for level in args.levels:
                sr = StochasticResonance(encoder, make_transforms(level))
                diff = (sr(x_adv)[0] - sr(x)[0]).abs()
                sums[level]['l1_per_token'] += diff.sum(dim=1).mean(dim=(1, 2)).sum().item()
                sums[level]['mean_abs'] += diff.mean(dim=(1, 2, 3)).sum().item()

        count += x.shape[0]
        log('Processed {} images'.format(count))

    log('')
    log('{:<22}'.format('Translation radius d') + ''.join('{:>10}'.format(level) for level in args.levels))
    for metric in ['l1_per_token', 'mean_abs']:
        log('{:<22}'.format(metric) + ''.join('{:>10.4f}'.format(sums[level][metric] / count) for level in args.levels))

    log.dump_json({'args': vars(args), 'results': {
        str(level): {k: v / count for k, v in sums[level].items()} for level in args.levels}})
