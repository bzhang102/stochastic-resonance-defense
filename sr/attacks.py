'''
L-infinity gradient attacks shared by all tasks.

Every attack takes loss_fn(x_adv, step) -> scalar to MAXIMIZE, so the same code
serves classification (cross entropy, C&W margin), dense prediction (disparity /
flow / depth error, CosPGD, SegPGD) and embeddings (negative cosine similarity).
Whether the attack is adaptive (differentiates through the defense) is decided by
which model loss_fn calls.
'''
import torch
import torch.nn.functional as F


def fgsm(loss_fn, x, epsilon, clip_min=0.0, clip_max=1.0, init_noise=0.0):
    '''
    Fast gradient sign method

    Args:
        loss_fn : callable
            loss_fn(x_adv, step) -> scalar loss to maximize
        x : tensor
            clean input
        epsilon : float
            L-infinity budget
        init_noise : float
            if > 0, the gradient is taken at x + U(-init_noise, init_noise) instead of x; needed
            when the loss is minimal at x (e.g. error against the model's own clean prediction),
            where the gradient is exactly zero

    Returns:
        tensor : adversarial input
    '''

    x = x.detach()
    x_adv = x + (2 * torch.rand_like(x) - 1) * init_noise if init_noise > 0 else x.clone()
    x_adv.requires_grad_(True)
    loss = loss_fn(x_adv, 0)
    grad, = torch.autograd.grad(loss, x_adv)

    x_adv = x + epsilon * grad.sign()

    return torch.clamp(x_adv, clip_min, clip_max).detach()


def attack_budget(epsilon, alpha, space, std, device):
    '''
    PGD budget for an attack in
        pixel      : [0, 1] images, clipped to the valid range
        normalized : the model's normalized input (x - mean) / std, unclipped; a budget epsilon
                     equals epsilon * std per channel in pixel space
        raw255     : unnormalized 0-255 images (e.g. mmseg pipelines that normalize inside the
                     model), clipped; a budget epsilon equals epsilon / 255 in pixel space

    Returns:
        (epsilon, alpha, clip_min, clip_max) to pass to pgd
    '''

    if space == 'pixel':
        return epsilon, alpha, 0.0, 1.0
    if space == 'raw255':
        return epsilon / 255.0, alpha / 255.0, 0.0, 1.0
    if space == 'normalized':
        std = torch.as_tensor(std, dtype=torch.float32, device=device).view(1, -1, 1, 1)
        return epsilon * std, alpha * std, -float('inf'), float('inf')
    raise ValueError('Unknown attack space: {}'.format(space))


def pgd(loss_fn, x, epsilon, alpha, n_step, random_start=False, clip_min=0.0, clip_max=1.0, init_noise=0.0):
    '''
    Projected gradient descent (I-FGSM when random_start is False)

    Args:
        loss_fn : callable
            loss_fn(x_adv, step) -> scalar loss to maximize; step is 1-indexed
        x : tensor
            clean input
        epsilon : float
            L-infinity budget
        alpha : float
            step size
        n_step : int
            number of iterations
        random_start : bool
            initialize uniformly in the epsilon ball
        init_noise : float
            if > 0 (and not random_start), start from x + U(-init_noise, init_noise); see fgsm

    Returns:
        tensor : adversarial input
    '''

    x = x.detach()
    x_adv = x.clone()

    if random_start:
        # epsilon may be a scalar or a per-channel tensor (see attack_budget)
        x_adv = x_adv + (2 * torch.rand_like(x) - 1) * epsilon
        x_adv = torch.clamp(x_adv, clip_min, clip_max)
    elif init_noise > 0:
        x_adv = torch.clamp(x_adv + (2 * torch.rand_like(x) - 1) * init_noise, clip_min, clip_max)

    for step in range(1, n_step + 1):
        x_adv.requires_grad_(True)
        loss = loss_fn(x_adv, step)
        grad, = torch.autograd.grad(loss, x_adv)

        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, clip_min, clip_max).detach()

    return x_adv


'''
Classification losses
'''
def cross_entropy_loss(model, y):

    def loss_fn(x, step):
        return F.cross_entropy(model(x), y, reduction='sum')

    return loss_fn


def cw_loss(model, y, confidence=50.0):
    '''
    L-infinity C&W margin loss as in the FSR codebase: -clamp(real - other + kappa, min=0)
    '''

    def loss_fn(x, step):
        logits = model(x)
        one_hot = F.one_hot(y, logits.shape[1]).to(logits.dtype)
        real = (one_hot * logits).sum(dim=1)
        other = ((1.0 - one_hot) * logits - one_hot * 1e4).max(dim=1)[0]
        return (-torch.clamp(real - other + confidence, min=0.0)).sum()

    return loss_fn


'''
Segmentation losses (per-pixel cross entropy variants)
'''
def cospgd_loss(model, y, ignore_index=255):
    '''
    CosPGD (Agnihotri et al.): per-pixel CE weighted by the cosine similarity between
    softmax(prediction) and the one-hot label
    '''

    def loss_fn(x, step):
        logits = model(x)
        n_class = logits.shape[1]
        valid = (y != ignore_index)
        target = torch.where(valid, y, torch.zeros_like(y))

        ce = F.cross_entropy(logits, target, reduction='none')

        one_hot = F.one_hot(target, n_class).permute(0, 3, 1, 2).to(logits.dtype)
        cosine = F.cosine_similarity(F.softmax(logits, dim=1), one_hot, dim=1)

        return (cosine.detach() * ce * valid).sum() / valid.sum().clamp(min=1)

    return loss_fn


def segpgd_loss(model, y, n_step, ignore_index=255):
    '''
    SegPGD (Gu et al.): L = (1 - lambda) CE over correctly classified pixels
                          + lambda CE over wrongly classified pixels,  lambda(t) = (t - 1) / (2T)
    '''

    def loss_fn(x, step):
        logits = model(x)
        valid = (y != ignore_index)
        target = torch.where(valid, y, torch.zeros_like(y))

        ce = F.cross_entropy(logits, target, reduction='none')
        correct = (logits.argmax(dim=1) == target) & valid
        wrong = (~correct) & valid

        lam = (max(step, 1) - 1) / (2.0 * n_step)
        n_valid = valid.sum().clamp(min=1)

        return ((1.0 - lam) * (ce * correct).sum() + lam * (ce * wrong).sum()) / n_valid

    return loss_fn


def run_attack(name, loss_fn, x, epsilon, alpha=None, n_step=10, random_start=False,
               clip_min=0.0, clip_max=1.0, init_noise=0.0):
    '''
    Dispatches fgsm / pgd / none
    '''

    if name in ['none', 'clean']:
        return x.detach()
    if name == 'fgsm':
        return fgsm(loss_fn, x, epsilon, clip_min, clip_max, init_noise=init_noise)
    if name in ['pgd', 'ifgsm']:
        alpha = epsilon / 4.0 if alpha is None else alpha
        return pgd(loss_fn, x, epsilon, alpha, n_step, random_start, clip_min, clip_max, init_noise=init_noise)

    raise ValueError('Unsupported attack: {}'.format(name))
