'''
Adversarial training (AT) of the CLIP vision tower for the Table 6 comparison.

Uses the COCO-Caption validation instances after the first 500 (which are held out for
evaluation). Each step crafts PGD examples (same attack as evaluation: eps 0.1, alpha 0.02,
10 steps, minimizing image-text cosine similarity) and fine-tunes the vision tower to
maximize the cosine similarity on them. The text tower is frozen.

Example:
    python vlm/train_clip_at.py --output_path checkpoints/clip_at/vision.pth
'''
import argparse, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from sr import attacks
from sr.utils import set_seed, get_device
from vlm.clip_sr import CLIPImageEncoder, clip_preprocess, encode_texts


parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='openai/clip-vit-large-patch14-336')
parser.add_argument('--dataset', type=str, default='lmms-lab/COCO-Caption')
parser.add_argument('--split', type=str, default='val')
parser.add_argument('--n_heldout', type=int, default=500, help='First instances reserved for evaluation')
parser.add_argument('--n_train_max', type=int, default=-1)
parser.add_argument('--n_caption', type=int, default=5)
parser.add_argument('--epochs', type=int, default=1)
parser.add_argument('--lr', type=float, default=1e-5)
parser.add_argument('--weight_decay', type=float, default=0.1)
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--epsilon', type=float, default=0.1)
parser.add_argument('--alpha', type=float, default=0.02)
parser.add_argument('--n_step', type=int, default=10)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
args = parser.parse_args()


if __name__ == '__main__':

    from datasets import load_dataset
    from transformers import CLIPModel, CLIPTokenizer

    set_seed(1)
    device = get_device(args.device)

    model = CLIPModel.from_pretrained(args.model).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(args.model)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.vision_model.parameters():
        p.requires_grad_(True)

    encoder = CLIPImageEncoder(model, level=0).to(device)
    preprocess = clip_preprocess(model.config.vision_config.image_size)

    dataset = load_dataset(args.dataset, split=args.split)
    end = len(dataset) if args.n_train_max < 0 else min(len(dataset), args.n_heldout + args.n_train_max)
    dataset = dataset.select(range(args.n_heldout, end))

    optimizer = torch.optim.AdamW(
        list(model.vision_model.parameters()) + list(model.visual_projection.parameters()),
        lr=args.lr, weight_decay=args.weight_decay)
    for p in model.visual_projection.parameters():
        p.requires_grad_(True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)

    step = 0
    for epoch in range(args.epochs):
        order = torch.randperm(len(dataset)).tolist()
        for start in range(0, len(order), args.batch_size):
            batch = dataset[order[start:start + args.batch_size]]
            images = torch.stack([preprocess(image.convert('RGB')) for image in batch['image']]).to(device)
            with torch.no_grad():
                targets = torch.stack([
                    torch.nn.functional.normalize(encode_texts(model, tokenizer, c[:args.n_caption], device).mean(0), dim=-1)
                    for c in batch['answer']])

            model.eval()
            x_adv = attacks.pgd(lambda x, s: -(encoder(x) * targets).sum(), images,
                                args.epsilon, args.alpha, args.n_step)
            model.train()

            loss = 1.0 - (encoder(x_adv) * targets).sum(dim=-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step += 1
            if step % 20 == 0:
                print('epoch {} step {}  adversarial cosine {:.4f}'.format(epoch + 1, step, 1.0 - loss.item()), flush=True)

        torch.save(model.vision_model.state_dict(), args.output_path)
        print('Saved vision tower to {}'.format(args.output_path))
