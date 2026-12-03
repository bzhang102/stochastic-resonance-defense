'''
Stochastic resonance on MLP-Mixer, CIFAR-10 (Appendix F, Table 15).

An ImageNet-pretrained MLP-Mixer is frozen, a linear head is fit on CIFAR-10 (images
upsampled to 224), and SR is applied at the layer before the prediction head.
Attacks operate on the 32x32 images (through the upsampling); SR translations act on the
224x224 lattice the network sees.

Example:
    python classification/run_mixer_cifar10.py --output_path outputs/cifar10/mixer \
        --sr_levels 1 2 3 --epsilons 2 4 8
'''
import argparse, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.nn.functional as F
from sr import add_sr_arguments
from sr.utils import set_seed, get_device, Logger
from classification.common import generic_attack_settings, evaluate_defenses, format_table, cifar10_loader
from classification.sr_models import staged_timm_mixer, DefendedClassifier


parser = argparse.ArgumentParser()
parser.add_argument('--arch', type=str, default='mixer_b16_224.goog_in21k_ft_in1k')
parser.add_argument('--data_dir', type=str, default='data/cifar10')
parser.add_argument('--head_path', type=str, default=None,
    help='Linear head checkpoint; trained and saved to <output_path>/head.pth if missing')
parser.add_argument('--head_epochs', type=int, default=10)
parser.add_argument('--head_lr', type=float, default=1e-3)
parser.add_argument('--attacks', type=str, nargs='+', default=['fgsm', 'pgd10'])
parser.add_argument('--epsilons', type=float, nargs='+', default=[2, 4, 8], help='Units of 1/255')
parser.add_argument('--adaptive', action='store_true')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--n_sample_max', type=int, default=-1)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
add_sr_arguments(parser, default_level=1)
args = parser.parse_args()


class Upsampled(nn.Module):
    '''
    Upsamples CIFAR images to the network resolution before the (defended) classifier
    '''

    def __init__(self, classifier, size=224):
        super(Upsampled, self).__init__()
        self.classifier = classifier
        self.size = size

    def forward(self, x):
        return self.classifier(F.interpolate(x, size=(self.size, self.size), mode='bilinear', align_corners=False))


def train_head(staged, device, log):
    '''
    Fits the linear head on frozen pooled Mixer features of the CIFAR-10 training set
    '''

    loader = cifar10_loader(args.data_dir, batch_size=args.batch_size, train=True)

    features, labels = [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            x = F.interpolate(x.to(device), size=(224, 224), mode='bilinear', align_corners=False)
            tokens = staged.model.forward_features(staged.normalize(x))
            features.append(tokens.mean(dim=1).cpu())
            labels.append(y)
            if i % 50 == 0:
                log('Extracting features {}/{}'.format(i, len(loader)))

    features, labels = torch.cat(features), torch.cat(labels)

    head = staged.classifier
    optimizer = torch.optim.Adam(head.parameters(), lr=args.head_lr)
    dataset = torch.utils.data.TensorDataset(features, labels)

    for epoch in range(args.head_epochs):
        correct, total = 0, 0
        for f, y in torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True):
            f, y = f.to(device), y.to(device)
            logits = head(f)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
        log('Head epoch {}  train acc {:.2f}'.format(epoch + 1, 100.0 * correct / total))


if __name__ == '__main__':

    import timm

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)
    log('Arguments: {}'.format(vars(args)))

    model = timm.create_model(args.arch, pretrained=True).eval()
    config = timm.data.resolve_data_config({}, model=model)
    head = nn.Linear(model.num_features, 10)
    staged = staged_timm_mixer(model, mean=config['mean'], std=config['std'], head=head).to(device).eval()

    head_path = args.head_path or os.path.join(args.output_path, 'head.pth')
    if os.path.exists(head_path):
        head.load_state_dict(torch.load(head_path, map_location='cpu'))
    else:
        train_head(staged, device, log)
        torch.save(head.state_dict(), head_path)
        log('Saved linear head to {}'.format(head_path))
    head.eval()

    base = Upsampled(staged).eval()
    defended = {
        'sr_d{}'.format(level): Upsampled(DefendedClassifier(
            staged, defense='sr', level=level, split='last', family=args.sr_family,
            rotation_step=args.sr_rotation_step, fill=args.sr_fill,
            aggregation=args.sr_aggregation, chunk_size=args.sr_chunk_size, align=args.sr_align)).eval()
        for level in args.sr_levels if level > 0
    }

    loader = cifar10_loader(args.data_dir, batch_size=args.batch_size)

    attack_settings = {}
    for attack in args.attacks:
        for epsilon in args.epsilons:
            attack_settings['{}_eps{:g}'.format(attack, epsilon)] = generic_attack_settings(attack, epsilon / 255.0)

    results = evaluate_defenses(
        base, defended, loader, attack_settings, device,
        adaptive=args.adaptive, log=log, n_sample_max=args.n_sample_max)

    log('')
    log('Results (top-1 accuracy %):')
    format_table(results, ['natural'] + list(attack_settings.keys()), log=log)
    log.dump_json({'args': vars(args), 'results': results})
