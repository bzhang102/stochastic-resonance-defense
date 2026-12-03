'''
Shared pieces for the classification experiments: data, attack registry, evaluation loop.
'''
import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn.functional as F
from sr import attacks


'''
Attack registry. Settings for CIFAR-10 follow the FSR evaluation code:
eps = 8/255, PGD/C&W step 0.1 * eps, no random start, C&W = L-inf margin loss with kappa = 50.
'''
def cifar_attack_settings(epsilon=8.0 / 255.0):
    step = 0.1 * epsilon
    return {
        'fgsm': dict(kind='fgsm', epsilon=epsilon, loss='ce'),
        'pgd20': dict(kind='pgd', epsilon=epsilon, alpha=step, n_step=20, loss='ce'),
        'pgd100': dict(kind='pgd', epsilon=epsilon, alpha=step, n_step=100, loss='ce'),
        'cw': dict(kind='pgd', epsilon=epsilon, alpha=step, n_step=30, loss='cw'),
        'autoattack': dict(kind='autoattack', epsilon=epsilon),
    }


def generic_attack_settings(name, epsilon, n_step=10, alpha=None, random_start=False):
    '''
    fgsm or pgd<k> (e.g. pgd10) with step size alpha (default 2.5 * eps / steps)
    '''

    if name == 'fgsm':
        return dict(kind='fgsm', epsilon=epsilon, loss='ce')
    if name.startswith('pgd'):
        steps = int(name[3:]) if len(name) > 3 else n_step
        return dict(kind='pgd', epsilon=epsilon, n_step=steps,
                    alpha=alpha if alpha is not None else 2.5 * epsilon / steps,
                    random_start=random_start, loss='ce')
    if name == 'autoattack':
        return dict(kind='autoattack', epsilon=epsilon)
    raise ValueError('Unknown attack: {}'.format(name))


def generate(model, x, y, setting):
    '''
    Generates adversarial examples against model (white-box w.r.t. whatever model is given)
    '''

    kind = setting['kind']

    if kind == 'autoattack':
        try:
            from autoattack import AutoAttack
        except ImportError:
            raise ImportError('AutoAttack requires: pip install git+https://github.com/fra31/auto-attack')
        adversary = AutoAttack(model, norm='Linf', eps=setting['epsilon'], version='standard', verbose=False)
        return adversary.run_standard_evaluation(x, y, bs=x.shape[0]).detach()

    if setting.get('loss', 'ce') == 'cw':
        loss_fn = attacks.cw_loss(model, y, confidence=setting.get('confidence', 50.0))
    else:
        loss_fn = attacks.cross_entropy_loss(model, y)

    if kind == 'fgsm':
        return attacks.fgsm(loss_fn, x, setting['epsilon'])

    return attacks.pgd(
        loss_fn, x, setting['epsilon'], setting['alpha'], setting['n_step'],
        random_start=setting.get('random_start', False))


def topk_correct(logits, y, ks=(1,)):
    _, pred = logits.topk(max(ks), dim=1)
    match = pred.eq(y.view(-1, 1))
    return {k: match[:, :k].any(dim=1) for k in ks}


def evaluate_defenses(base_model, defended_models, loader, attack_settings, device,
                      adaptive=False, ks=(1,), log=print, n_sample_max=-1, adv_loader=None):
    '''
    Evaluates clean and adversarial accuracy of the undefended model and each defended model.

    Non-adaptive (default): adversarial examples are crafted once against the undefended
    model and fed to every defended model. Adaptive (worst case): adversarial examples are
    crafted separately against each defended model, differentiating through every SR pass.

    Args:
        base_model : nn.Module
            undefended classifier
        defended_models : dict[str, nn.Module]
            name -> defended classifier
        loader : DataLoader
            yields (x in [0, 1], y)
        attack_settings : dict[str, dict]
            attack name -> setting (see cifar_attack_settings)
        adv_loader : DataLoader
            optional precomputed adversarial examples (x_adv, y), evaluated as attack 'external'

    Returns:
        dict : results[model_name][attack_name][k] = accuracy (%), plus 'ensemble'
    '''

    names = ['no_defense'] + list(defended_models.keys())
    models = dict(no_defense=base_model, **defended_models)
    attack_names = ['natural'] + list(attack_settings.keys()) + (['external'] if adv_loader is not None else [])

    correct = {n: {a: {k: 0 for k in ks} for a in attack_names + ['ensemble']} for n in names}
    total = 0

    adv_iter = iter(adv_loader) if adv_loader is not None else None

    for batch, (x, y) in enumerate(loader):
        if n_sample_max > 0 and total >= n_sample_max:
            break

        x, y = x.to(device), y.to(device)
        n = x.shape[0]

        # Robust under all (non-AutoAttack) attacks, per model
        robust = {name: torch.ones(n, dtype=torch.bool, device=device) for name in names}

        # Crafted against the undefended model: used by no_defense, and by every defended
        # model in the non-adaptive setting
        adv_shared = {
            attack_name: generate(base_model, x, y, setting)
            for attack_name, setting in attack_settings.items()
        }

        external = None
        if adv_iter is not None:
            external, y_external = next(adv_iter)
            external = external.to(device)
            assert torch.equal(y_external.to(device), y), 'Adversarial inputs are not aligned with the dataset'

        for name in names:
            model = models[name]

            inputs = {'natural': x}
            for attack_name, setting in attack_settings.items():
                if adaptive and name != 'no_defense':
                    inputs[attack_name] = generate(model, x, y, setting)
                else:
                    inputs[attack_name] = adv_shared[attack_name]
            if external is not None:
                inputs['external'] = external

            for attack_name, x_input in inputs.items():
                with torch.no_grad():
                    hits = topk_correct(model(x_input), y, ks)
                for k in ks:
                    correct[name][attack_name][k] += hits[k].sum().item()
                # Ensemble: correct on the clean input and under every attack (as in FSR / CIFS)
                if attack_name not in ['autoattack', 'external']:
                    robust[name] &= hits[ks[0]]

            correct[name]['ensemble'][ks[0]] += robust[name].sum().item()

        total += n
        log('Batch {:4d}  samples={:6d}  '.format(batch + 1, total) + '  '.join(
            '{}: nat={:.2f} {}'.format(name, 100.0 * correct[name]['natural'][ks[0]] / total, ' '.join(
                '{}={:.2f}'.format(a, 100.0 * correct[name][a][ks[0]] / total)
                for a in attack_names[1:])) for name in names))

    results = {
        name: {a: {str(k): 100.0 * correct[name][a][k] / max(total, 1) for k in ks}
               for a in attack_names + (['ensemble'] if len(attack_settings) > 1 else [])}
        for name in names
    }
    results['n_sample'] = total
    return results


def format_table(results, attack_names, k='1', log=print):
    names = [n for n in results if n != 'n_sample']
    header = '{:<28}'.format('Method') + ''.join('{:>12}'.format(a) for a in attack_names)
    log(header)
    for name in names:
        log('{:<28}'.format(name) + ''.join(
            '{:>12.2f}'.format(results[name][a][k]) if a in results[name] else '{:>12}'.format('-')
            for a in attack_names))


'''
Data
'''
def cifar10_loader(data_dir, batch_size=128, train=False, num_workers=4, download=True):
    import torchvision
    import torchvision.transforms as T

    dataset = torchvision.datasets.CIFAR10(
        data_dir, train=train, download=download, transform=T.ToTensor())

    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def tensor_loader(path, batch_size=128):
    '''
    Loads precomputed inputs saved with torch.save({'x': N x 3 x H x W in [0, 1], 'y': N}, path)
    '''

    data = torch.load(path, map_location='cpu')
    dataset = torch.utils.data.TensorDataset(data['x'].float(), data['y'].long())
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
