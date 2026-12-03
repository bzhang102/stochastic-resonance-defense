'''
Semantic segmentation on Cityscapes under CosPGD / SegPGD with stochastic resonance (Table 4).

SR is applied to the (hierarchical) encoder of SegFormer: every stage's feature map is
ensembled at its own resolution, and the decode head runs once on the aggregated pyramid.
Reports mIoU and boundary mIoU (mIoU restricted to ground-truth pixels within
--boundary_width pixels of a label boundary).

Example:
    python segmentation/run_cityscapes.py --cityscapes_root data/cityscapes \
        --attacks cospgd segpgd --epsilons 2 4 8 --sr_levels 1 2 3 --output_path outputs/seg/cityscapes
'''
import argparse, glob, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sr import attacks, add_sr_arguments, sr_from_args
from sr.utils import set_seed, get_device, Logger, Normalize, IMAGENET_MEAN, IMAGENET_STD


parser = argparse.ArgumentParser()
parser.add_argument('--cityscapes_root', type=str, required=True,
    help='Root with leftImg8bit/val and gtFine/val')
parser.add_argument('--model', type=str, default='nvidia/segformer-b0-finetuned-cityscapes-1024-1024',
    help='Hugging Face SegFormer checkpoint')
parser.add_argument('--size', type=int, nargs=2, default=[512, 1024], help='Evaluation resolution (H, W)')
parser.add_argument('--attacks', type=str, nargs='+', default=['cospgd', 'segpgd'], help='cospgd, segpgd, pgd')
parser.add_argument('--epsilons', type=float, nargs='+', default=[2, 4, 8], help='Units of 1/255')
parser.add_argument('--alpha', type=float, default=0.01, help='Step size (CosPGD / SegPGD protocol)')
parser.add_argument('--n_step', type=int, default=20)
parser.add_argument('--adaptive', action='store_true')
parser.add_argument('--boundary_width', type=int, default=5)
parser.add_argument('--n_sample_max', type=int, default=-1)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
add_sr_arguments(parser, default_level=1)
args = parser.parse_args()


N_CLASS = 19
IGNORE = 255

# Cityscapes labelIds -> trainIds
ID_TO_TRAINID = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10,
                 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18}
LUT = np.full(256, IGNORE, dtype=np.uint8)
for k, v in ID_TO_TRAINID.items():
    LUT[k] = v


class Segmenter(torch.nn.Module):
    '''
    SegFormer on [0, 1] images; logits upsampled to the input size.
    level > 0 applies SR to the encoder (all four stages).
    '''

    def __init__(self, model):
        super(Segmenter, self).__init__()
        self.model = model
        self.normalize = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.level = 0

    def encoder(self, x):
        return tuple(self.model.segformer(x, output_hidden_states=True, return_dict=True).hidden_states)

    def forward(self, x):
        z = self.normalize(x)
        encoder = self.encoder if self.level == 0 else sr_from_args(self.encoder, args, self.level)
        logits = self.model.decode_head(list(encoder(z)))
        return F.interpolate(logits, size=x.shape[-2:], mode='bilinear', align_corners=False)


def samples():
    images = sorted(glob.glob(os.path.join(args.cityscapes_root, 'leftImg8bit', 'val', '*', '*_leftImg8bit.png')))
    for path in images:
        label_path = path.replace('leftImg8bit', 'gtFine', 1).replace('_leftImg8bit.png', '_gtFine_labelIds.png')
        yield path, label_path


def load(path, label_path):
    height, width = args.size
    image = Image.open(path).convert('RGB').resize((width, height), Image.BILINEAR)
    label = Image.open(label_path).resize((width, height), Image.NEAREST)
    image = torch.from_numpy(np.asarray(image, np.float32) / 255.0).permute(2, 0, 1)
    label = torch.from_numpy(LUT[np.asarray(label, np.uint8)].astype(np.int64))
    return image, label


def boundary_mask(label, width):
    '''
    Pixels within width of a change in ground-truth label
    '''

    lab = label.float().unsqueeze(0).unsqueeze(0)
    k = 2 * width + 1
    dilated = F.max_pool2d(lab, k, stride=1, padding=width)
    eroded = -F.max_pool2d(-lab, k, stride=1, padding=width)
    return (dilated != eroded).squeeze()


def confusion(pred, label, mask=None):
    valid = label != IGNORE
    if mask is not None:
        valid &= mask
    index = label[valid] * N_CLASS + pred[valid]
    return torch.bincount(index, minlength=N_CLASS ** 2).view(N_CLASS, N_CLASS).cpu()


def miou(matrix):
    matrix = matrix.double()
    intersection = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - intersection
    present = union > 0
    return 100.0 * (intersection[present] / union[present]).mean().item()


if __name__ == '__main__':

    from transformers import SegformerForSemanticSegmentation

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)
    log('Arguments: {}'.format(vars(args)))

    segmenter = Segmenter(SegformerForSemanticSegmentation.from_pretrained(args.model).eval()).to(device).eval()

    levels = [0] + [level for level in args.sr_levels if level > 0]
    settings = ['clean'] + ['{}_eps{:g}'.format(a, e) for a in args.attacks for e in args.epsilons]
    matrices = {(s, l, b): torch.zeros(N_CLASS, N_CLASS, dtype=torch.long)
                for s in settings for l in levels for b in [False, True]}

    def make_loss(attack, y):
        if attack == 'cospgd':
            return attacks.cospgd_loss(segmenter, y, IGNORE)
        if attack == 'segpgd':
            return attacks.segpgd_loss(segmenter, y, args.n_step, IGNORE)
        return lambda x, step: F.cross_entropy(segmenter(x), y, ignore_index=IGNORE)

    count = 0
    for path, label_path in samples():
        if 0 < args.n_sample_max <= count:
            break

        image, label = load(path, label_path)
        x, y = image.unsqueeze(0).to(device), label.unsqueeze(0).to(device)
        boundary = boundary_mask(label, args.boundary_width).to(device)

        for setting in settings:
            if setting == 'clean':
                inputs = {level: x for level in levels}
            else:
                attack, eps = setting.split('_eps')
                eps = float(eps) / 255.0

                def craft(level):
                    segmenter.level = level
                    return attacks.pgd(make_loss(attack, y), x, eps, args.alpha, args.n_step, random_start=True)

                base = craft(0)
                inputs = {level: (craft(level) if args.adaptive and level > 0 else base) for level in levels}

            for level in levels:
                segmenter.level = level
                with torch.no_grad():
                    pred = segmenter(inputs[level]).argmax(dim=1)[0]
                matrices[(setting, level, False)] += confusion(pred, label.to(device))
                matrices[(setting, level, True)] += confusion(pred, label.to(device), boundary)

        segmenter.level = 0
        count += 1
        log('{:4d} {}  '.format(count, os.path.basename(path)) + '  '.join(
            '{}/d{}={:.2f}'.format(s, l, miou(matrices[(s, l, False)])) for s in settings for l in levels))

    log('')
    results = {}
    for boundary in [False, True]:
        log('{} ({} images):'.format('Boundary mIoU' if boundary else 'mIoU', count))
        log('{:<20}'.format('Setting') + ''.join('{:>10}'.format('No SR' if l == 0 else 'd={}'.format(l)) for l in levels))
        for setting in settings:
            values = [miou(matrices[(setting, level, boundary)]) for level in levels]
            results.setdefault('boundary_miou' if boundary else 'miou', {})[setting] = dict(zip(map(str, levels), values))
            log('{:<20}'.format(setting) + ''.join('{:>10.2f}'.format(v) for v in values))

    log.dump_json({'args': vars(args), 'n_image': count, 'results': results})
