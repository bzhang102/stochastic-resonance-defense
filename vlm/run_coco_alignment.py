'''
Vision-language alignment under PGD with stochastic resonance (Section 4.3, Appendix J, Table 6).

CLIP ViT-L/14 @ 336px (the vision tower of LLaVA-13B). Evaluation on the first 500 instances
of the COCO-Caption validation split; the target text embedding is the mean of the
normalized embeddings of the first 5 captions. PGD: eps = 0.1, alpha = 0.02, 10 iterations,
minimizing the cosine similarity between image and text embeddings. Reports the mean cosine
similarity (clean, attacked without defense, attacked with SR at each level). Pass
--vision_checkpoint to evaluate an adversarially trained vision tower (train_clip_at.py).

Example:
    python vlm/run_coco_alignment.py --sr_levels 1 2 3 --output_path outputs/vlm/coco
    python vlm/run_coco_alignment.py --vision_checkpoint checkpoints/clip_at/vision.pth \
        --sr_levels 1 2 3 --output_path outputs/vlm/coco_at
'''
import argparse, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from sr import attacks, add_sr_arguments
from sr.utils import set_seed, get_device, Logger, error_reduced, CLIP_STD
from vlm.clip_sr import CLIPImageEncoder, clip_preprocess, encode_texts


parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='openai/clip-vit-large-patch14-336')
parser.add_argument('--vision_checkpoint', type=str, default=None, help='Adversarially trained vision tower')
parser.add_argument('--dataset', type=str, default='lmms-lab/COCO-Caption')
parser.add_argument('--split', type=str, default='val')
parser.add_argument('--n_eval', type=int, default=500)
parser.add_argument('--n_caption', type=int, default=5)
parser.add_argument('--epsilon', type=float, default=0.1)
parser.add_argument('--alpha', type=float, default=0.02)
parser.add_argument('--attack_space', type=str, default='pixel', choices=['pixel', 'normalized', 'raw255'],
    help='Budget in [0, 1] pixels (clipped), CLIP-normalized input units (unclipped), or 0-255 pixel units (clipped)')
parser.add_argument('--random_start', action='store_true')
parser.add_argument('--n_step', type=int, default=10)
parser.add_argument('--adaptive', action='store_true')
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
add_sr_arguments(parser, default_level=1)
args = parser.parse_args()


def caption_target(model, tokenizer, captions, device):
    embeddings = encode_texts(model, tokenizer, captions[:args.n_caption], device)
    return torch.nn.functional.normalize(embeddings.mean(dim=0), dim=-1)


if __name__ == '__main__':

    from datasets import load_dataset
    from transformers import CLIPModel, CLIPTokenizer

    set_seed(1)
    device = get_device(args.device)
    log = Logger(args.output_path)
    log('Arguments: {}'.format(vars(args)))

    model = CLIPModel.from_pretrained(args.model).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(args.model)
    if args.vision_checkpoint:
        model.vision_model.load_state_dict(torch.load(args.vision_checkpoint, map_location='cpu'))

    size = model.config.vision_config.image_size
    preprocess = clip_preprocess(size)
    encoder = CLIPImageEncoder(model, fill=args.sr_fill, aggregation=args.sr_aggregation,
                               chunk_size=args.sr_chunk_size, family=args.sr_family,
                               rotation_step=args.sr_rotation_step, align=args.sr_align).to(device).eval()

    dataset = load_dataset(args.dataset, split=args.split).select(range(args.n_eval))

    epsilon, alpha, clip_min, clip_max = attacks.attack_budget(
        args.epsilon, args.alpha, args.attack_space, CLIP_STD, device)

    levels = [level for level in args.sr_levels if level > 0]
    rows = ['clean', 'no_defense'] + ['sr_d{}'.format(level) for level in levels]
    sums = {row: 0.0 for row in rows}
    count = 0

    def cosine(images, targets, level):
        encoder.level = level
        return (encoder(images) * targets).sum(dim=-1)

    for start in range(0, len(dataset), args.batch_size):
        batch = dataset[start:start + args.batch_size]
        images = torch.stack([preprocess(image.convert('RGB')) for image in batch['image']]).to(device)
        targets = torch.stack([caption_target(model, tokenizer, c, device) for c in batch['answer']])

        def craft(level):
            loss_fn = lambda x, step: -cosine(x, targets, level).sum()
            return attacks.pgd(loss_fn, images, epsilon, alpha, args.n_step, random_start=args.random_start,
                               clip_min=clip_min, clip_max=clip_max)

        base_adv = craft(0)
        with torch.no_grad():
            sums['clean'] += cosine(images, targets, 0).sum().item()
            sums['no_defense'] += cosine(base_adv, targets, 0).sum().item()
            for level in levels:
                x_adv = base_adv
                if args.adaptive:
                    with torch.enable_grad():
                        x_adv = craft(level)
                sums['sr_d{}'.format(level)] += cosine(x_adv, targets, level).sum().item()

        count += images.shape[0]
        log('{:4d}/{}  '.format(count, len(dataset)) + '  '.join('{}={:.4f}'.format(r, sums[r] / count) for r in rows))

    results = {row: sums[row] / count for row in rows}
    log('')
    log('Mean image-text cosine similarity ({} images):'.format(count))
    for row in rows:
        extra = ''
        if row.startswith('sr_'):
            extra = '  (recovered {:.1f}%)'.format(error_reduced(results['no_defense'], results[row], results['clean']))
        log('{:<12}{:>10.4f}{}'.format(row, results[row], extra))

    log.dump_json({'args': vars(args), 'n_image': count, 'results': results})
