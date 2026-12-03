'''
Zero-shot ImageNet classification with CLIP ViT-B/32 under PGD-10 (eps = 1/255), with and
without stochastic resonance (Section 4.3, TTC protocol).

This script evaluates plain CLIP and CLIP + SR. The paper additionally stacks SR on top of
the TTC (Xing et al., CVPR 2025) and CSR (Nie et al., 2026) test-time defenses; those methods
are not reimplemented here. To reproduce those rows, use vlm.clip_sr.CLIPImageEncoder
(encode_image on [0, 1] images) as the image encoder inside the TTC / CSR codebases:
for TTC, encode the counterattacked image with SR; for CSR, classify the rectified image
with SR.

Example:
    python vlm/run_zeroshot_imagenet.py --imagenet_val data/imagenet/val --sr_levels 3 \
        --output_path outputs/vlm/zeroshot
'''
import argparse, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torchvision
from sr import attacks, add_sr_arguments
from sr.utils import set_seed, get_device, Logger
from vlm.clip_sr import CLIPImageEncoder, clip_preprocess, encode_texts


parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='openai/clip-vit-base-patch32')
parser.add_argument('--imagenet_val', type=str, required=True, help='ImageFolder layout, standard synset order')
parser.add_argument('--prompt', type=str, default='a photo of a {}.')
parser.add_argument('--epsilon', type=float, default=1.0 / 255.0)
parser.add_argument('--alpha', type=float, default=None, help='Default: eps / 4')
parser.add_argument('--n_step', type=int, default=10)
parser.add_argument('--adaptive', action='store_true')
parser.add_argument('--n_sample_max', type=int, default=5000)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
add_sr_arguments(parser, default_level=3)
args = parser.parse_args()


if __name__ == '__main__':

    from transformers import CLIPModel, CLIPTokenizer

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)
    log('Arguments: {}'.format(vars(args)))

    model = CLIPModel.from_pretrained(args.model).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(args.model)
    encoder = CLIPImageEncoder(model, fill=args.sr_fill, aggregation=args.sr_aggregation,
                               chunk_size=args.sr_chunk_size).eval()

    classnames = torchvision.models.ResNet50_Weights.IMAGENET1K_V1.meta['categories']
    text = encode_texts(model, tokenizer, [args.prompt.format(c) for c in classnames], device)
    scale = model.logit_scale.exp().item()

    dataset = torchvision.datasets.ImageFolder(args.imagenet_val, transform=clip_preprocess(model.config.vision_config.image_size))
    assert len(dataset.classes) == 1000, 'Expected the 1000 ImageNet classes in synset order'
    if 0 < args.n_sample_max < len(dataset):
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:args.n_sample_max].tolist()
        dataset = torch.utils.data.Subset(dataset, indices)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=8)

    def classifier(level):
        def logits(x):
            encoder.level = level
            return scale * encoder(x) @ text.t()
        return logits

    alpha = args.alpha if args.alpha is not None else args.epsilon / 4.0
    levels = [0] + [level for level in args.sr_levels if level > 0]
    correct = {(level, name, k): 0 for level in levels for name in ['clean', 'pgd'] for k in [1, 5]}
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        base_adv = attacks.pgd(attacks.cross_entropy_loss(classifier(0), y), x, args.epsilon, alpha, args.n_step)

        for level in levels:
            x_adv = attacks.pgd(attacks.cross_entropy_loss(classifier(level), y), x, args.epsilon, alpha, args.n_step) \
                if args.adaptive and level > 0 else base_adv
            with torch.no_grad():
                for name, inputs in [('clean', x), ('pgd', x_adv)]:
                    top5 = classifier(level)(inputs).topk(5, dim=1)[1]
                    correct[(level, name, 1)] += (top5[:, 0] == y).sum().item()
                    correct[(level, name, 5)] += (top5 == y[:, None]).any(dim=1).sum().item()

        total += y.numel()
        log('{:6d}  '.format(total) + '  '.join('d{}: clean={:.2f} pgd={:.2f}'.format(
            l, 100.0 * correct[(l, 'clean', 1)] / total, 100.0 * correct[(l, 'pgd', 1)] / total) for l in levels))

    results = {'d{}'.format(l): {'{}_top{}'.format(n, k): 100.0 * correct[(l, n, k)] / total
                                 for n in ['clean', 'pgd'] for k in [1, 5]} for l in levels}
    log('')
    for name, row in results.items():
        log('{:<6} '.format(name) + '  '.join('{}={:.2f}'.format(k, v) for k, v in row.items()))
    log.dump_json({'args': vars(args), 'n_image': total, 'results': results})
