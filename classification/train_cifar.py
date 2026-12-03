'''
Trains CIFAR-10 classifiers used in the paper when no public checkpoint exists:

    - standard ResNet-50 for CIFAR-10-C and clean accuracy (Table 11)
    - Madry adversarial training (AT, PGD-10, eps 8/255, step 2/255) for the AT ResNet-18 of Table 1

Example:
    python classification/train_cifar.py --arch resnet50 --output_path checkpoints/cifar10/resnet50.pth
    python classification/train_cifar.py --arch resnet18 --adversarial --output_path checkpoints/cifar10/at_resnet18.pth
'''
import argparse, os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from sr import attacks
from sr.utils import set_seed, get_device
from classification.models.cifar_resnet import ResNet18, ResNet50
from classification.models.wideresnet import WideResNet34


parser = argparse.ArgumentParser()
parser.add_argument('--arch', type=str, default='resnet50', choices=['resnet18', 'resnet50', 'wrn34'])
parser.add_argument('--data_dir', type=str, default='data/cifar10')
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=0.1)
parser.add_argument('--weight_decay', type=float, default=5e-4)
parser.add_argument('--adversarial', action='store_true', help='Madry PGD adversarial training')
parser.add_argument('--epsilon', type=float, default=8.0 / 255.0)
parser.add_argument('--alpha', type=float, default=2.0 / 255.0)
parser.add_argument('--n_step', type=int, default=10)
parser.add_argument('--output_path', type=str, required=True)
parser.add_argument('--device', type=str, default='auto')
args = parser.parse_args()


if __name__ == '__main__':

    set_seed(1)
    device = get_device(args.device)

    model = {'resnet18': ResNet18, 'resnet50': ResNet50, 'wrn34': WideResNet34}[args.arch]().to(device)

    train_set = torchvision.datasets.CIFAR10(args.data_dir, train=True, download=True, transform=T.Compose([
        T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()]))
    test_set = torchvision.datasets.CIFAR10(args.data_dir, train=False, download=True, transform=T.ToTensor())

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=256, shuffle=False, num_workers=4)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            if args.adversarial:
                model.eval()
                x = attacks.pgd(attacks.cross_entropy_loss(model, y), x, args.epsilon, args.alpha,
                                args.n_step, random_start=True)
                model.train()

            loss = F.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
                total += y.numel()
        print('Epoch {:3d}  loss {:.4f}  test acc {:.2f}'.format(epoch + 1, loss.item(), 100.0 * correct / total), flush=True)

        torch.save({'state_dict': model.state_dict()}, args.output_path)
