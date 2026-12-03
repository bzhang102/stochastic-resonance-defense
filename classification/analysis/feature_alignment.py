'''
Feature alignment under translations vs rotations (Appendix E.2, Table 14).

For each residual block of ImageNet ResNet-50, compares the original feature phi(x) with
the inverse-aligned feature A_g(phi(g(x))) of each non-identity transformation, and
reports mean Pearson correlation and cosine similarity.

Example:
    python classification/analysis/feature_alignment.py --imagenet_val data/imagenet/val \
        --level 1 --output_path outputs/analysis/alignment
'''
import argparse, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from sr.core import make_transforms, aligned_members
from sr.utils import set_seed, get_device, Logger
from classification.sr_models import staged_torchvision_resnet


parser = argparse.ArgumentParser()
parser.add_argument('--imagenet_val', type=str, required=True)
parser.add_argument('--level', type=int, default=1, help='Resonance level d for both families')
parser.add_argument('--rotation_step', type=float, default=1.0)
parser.add_argument('--n_sample_max', type=int, default=1000)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
args = parser.parse_args()


def pearson(a, b):
    a = a.flatten(1) - a.flatten(1).mean(dim=1, keepdim=True)
    b = b.flatten(1) - b.flatten(1).mean(dim=1, keepdim=True)
    return F.cosine_similarity(a, b, dim=1)


if __name__ == '__main__':

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)

    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    staged = staged_torchvision_resnet(model.eval()).to(device).eval()

    dataset = torchvision.datasets.ImageFolder(
        args.imagenet_val, transform=T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()]))
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:args.n_sample_max].tolist()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=args.batch_size)

    families = {
        'translation': [g for g in make_transforms(args.level, 'translation') if not g.is_identity()],
        'rotation': [g for g in make_transforms(args.level, 'rotation', rotation_step=args.rotation_step)
                     if not g.is_identity()],
    }
    blocks = ['layer1', 'layer2', 'layer3', 'layer4']
    sums = {(b, f, m): 0.0 for b in blocks for f in families for m in ['corr', 'cos']}
    count = 0

    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            for block in blocks:
                encoder = lambda z: staged.encode(z, block)
                reference = encoder(x)
                for family, transforms in families.items():
                    members = aligned_members(encoder, x, transforms)
                    sums[(block, family, 'corr')] += sum(pearson(m, reference).sum().item() for m in members) / len(members)
                    sums[(block, family, 'cos')] += sum(
                        F.cosine_similarity(m.flatten(1), reference.flatten(1), dim=1).sum().item()
                        for m in members) / len(members)
            count += x.shape[0]
            log('Processed {} images'.format(count))

    log('')
    log('{:<10}{:>14}{:>14}{:>16}{:>16}'.format('Layer', 'Corr (Trans.)', 'Corr (Rot.)', 'CosSim (Trans.)', 'CosSim (Rot.)'))
    results = {}
    for i, block in enumerate(blocks):
        row = {key: sums[(block, f, m)] / count for key, (f, m) in {
            'corr_translation': ('translation', 'corr'), 'corr_rotation': ('rotation', 'corr'),
            'cos_translation': ('translation', 'cos'), 'cos_rotation': ('rotation', 'cos')}.items()}
        results[block] = row
        log('Block {:<4}{:>14.4f}{:>14.4f}{:>16.4f}{:>16.4f}'.format(
            i + 1, row['corr_translation'], row['corr_rotation'], row['cos_translation'], row['cos_rotation']))

    log.dump_json({'args': vars(args), 'results': results})
