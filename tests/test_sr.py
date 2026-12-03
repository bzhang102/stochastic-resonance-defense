'''
Tests for the stochastic resonance package and every task integration, using small random
models (no datasets or pretrained weights needed).

    python -m pytest tests -q        or        python tests/test_sr.py
'''
import os, sys, types

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from sr import attacks
from sr.core import (
    translate, rotate, translation_set, rotation_set, make_transforms, StochasticResonance,
    OutputEnsemble, LatentNoise, install_wrapper, remove_wrapper, aligned_members)

torch.manual_seed(0)


def _has(module):
    try:
        __import__(module)
        return True
    except ImportError:
        return False


'''
Core
'''
def test_translate_matches_roll_with_zero_fill():
    x = torch.randn(2, 3, 10, 12)
    for (u, v) in [(2, 0), (-3, 1), (1, -2), (0, 0)]:
        t = translate(x, u, v)
        r = torch.roll(x, shifts=(v, u), dims=(2, 3))
        ys = slice(max(v, 0), 10 + min(v, 0))
        xs = slice(max(u, 0), 12 + min(u, 0))
        assert torch.equal(t[..., ys, xs], r[..., ys, xs])
        mask = torch.ones_like(x, dtype=torch.bool)
        mask[..., ys, xs] = False
        assert (t[mask] == 0).all()


def test_fill_modes():
    x = torch.arange(16.).view(1, 1, 4, 4)
    assert torch.equal(translate(x, 1, 0, 'circular'), torch.roll(x, 1, dims=3))
    assert torch.equal(translate(x, 1, 0, 'replicate')[..., 0], x[..., 0])
    assert torch.equal(translate(x, 1, 0, 'reflect')[..., 0], x[..., 1])


def test_transform_sets():
    assert len(translation_set(1)) == 9 and len(translation_set(2)) == 25 and len(translation_set(3)) == 49
    assert len(translation_set(2, 1)) == 15
    assert len(rotation_set(1)) == 9 and any(g.is_identity() for g in rotation_set(2))


def test_identity_encoder_reproduces_input():
    x = torch.randn(1, 3, 16, 16)
    out = StochasticResonance(lambda z: z, translation_set(2))(x)
    assert torch.allclose(out[..., 2:-2, 2:-2], x[..., 2:-2, 2:-2], atol=1e-6)
    out = StochasticResonance(lambda z: z, translation_set(2), aggregation='valid')(x)
    assert torch.allclose(out, x, atol=1e-6)


def test_alignment_direction_with_shift_equivariant_encoder():
    '''SR of a stride-1 conv equals the conv away from borders only if alignment inverts g'''
    conv = nn.Conv2d(3, 8, 3, padding=1)
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out, ref = StochasticResonance(conv, translation_set(2, 1))(x), conv(x)
    assert torch.allclose(out[..., 4:-4, 4:-4], ref[..., 4:-4, 4:-4], atol=1e-5)


def test_rotation_round_trip():
    # Smooth image, so bilinear resampling is accurate
    x = F.interpolate(torch.randn(1, 2, 8, 8), size=(64, 64), mode='bilinear', align_corners=False)
    crop = (Ellipsis, slice(16, -16), slice(16, -16))

    def similarity(a):
        return F.cosine_similarity(a[crop].flatten(), x[crop].flatten(), dim=0)

    assert similarity(rotate(rotate(x, 10.0), -10.0)) > 0.99
    assert similarity(rotate(rotate(x, 10.0), 10.0)) < similarity(rotate(rotate(x, 10.0), -10.0))
    assert torch.equal(rotate(x, 0.0), x)


def test_pyramid_tuple_chunking_and_level0():
    class Pyramid(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv2d(3, 4, 3, stride=4, padding=1)
            self.b = nn.Conv2d(4, 4, 3, stride=2, padding=1)

        def forward(self, z):
            a = self.a(z)
            return a, self.b(a)

    enc = Pyramid()
    x = torch.randn(2, 3, 32, 48)
    with torch.no_grad():
        full = StochasticResonance(enc, translation_set(1))(x)
        chunked = StochasticResonance(enc, translation_set(1), chunk_size=4)(x)
        ref = enc(x)
        assert isinstance(full, tuple) and [o.shape for o in full] == [r.shape for r in ref]
        for a, b in zip(full, chunked):
            assert torch.allclose(a, b, atol=1e-5)
        for a, b in zip(StochasticResonance(enc, translation_set(0))(x), ref):
            assert torch.equal(a, b)


def test_non_spatial_outputs_are_averaged():
    def enc(z):
        return z.mean(dim=1, keepdim=True), z.flatten(1).sum(dim=1, keepdim=True)

    x = torch.randn(2, 3, 8, 8)
    transforms = translation_set(1)
    _, vector = StochasticResonance(enc, transforms)(x)
    expected = torch.stack([enc(g.apply(x))[1] for g in transforms]).mean(dim=0)
    assert torch.allclose(vector, expected, atol=1e-5)


def test_aligned_members_and_output_ensemble():
    conv = nn.Conv2d(3, 4, 3, padding=1)
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        members = aligned_members(conv, x, translation_set(1))
        assert len(members) == 9 and members[0].shape == (1, 4, 16, 16)
        assert torch.allclose(torch.stack(members).mean(0), StochasticResonance(conv, translation_set(1))(x), atol=1e-5)
        ensemble = OutputEnsemble(conv, translation_set(1))(x)
        assert torch.allclose(ensemble[..., 2:-2, 2:-2], conv(x)[..., 2:-2, 2:-2], atol=1e-5)


def test_install_wrapper_shadows_module_and_method():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature = nn.Conv2d(3, 3, 1)

        def method(self, x):
            return x * 2

    net = Net()
    keys = list(net.state_dict().keys())
    install_wrapper(net, 'feature', lambda enc: (lambda x: enc(x) * 0))
    install_wrapper(net, 'method', lambda enc: (lambda x: enc(x) + 1))
    x = torch.ones(1, 3, 2, 2)
    assert (net.feature(x) == 0).all() and (net.method(x) == 3).all()
    assert list(net.state_dict().keys()) == keys
    remove_wrapper(net, 'feature')
    remove_wrapper(net, 'method')
    assert (net.method(x) == 2).all() and not (net.feature(x) == 0).all()


def test_latent_noise_changes_features():
    out = LatentNoise(lambda z: z, sigma=0.5)(torch.randn(1, 2, 8, 8))
    assert out.shape == (1, 2, 8, 8)


'''
Attacks
'''
def test_attacks_respect_budget_and_increase_loss():
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 5))
    x, y = torch.rand(4, 3, 8, 8), torch.randint(0, 5, (4,))
    for loss_fn in [attacks.cross_entropy_loss(model, y), attacks.cw_loss(model, y)]:
        for x_adv in [attacks.fgsm(loss_fn, x, 0.03), attacks.pgd(loss_fn, x, 0.03, 0.01, 5, random_start=True)]:
            assert (x_adv - x).abs().max() <= 0.03 + 1e-6 and x_adv.min() >= 0 and x_adv.max() <= 1
    loss_fn = attacks.cross_entropy_loss(model, y)
    assert loss_fn(attacks.pgd(loss_fn, x, 0.03, 0.01, 5), 0) > loss_fn(x, 0)


def test_segmentation_losses():
    model = nn.Conv2d(3, 4, 1)
    x = torch.rand(1, 3, 8, 8)
    y = torch.randint(0, 4, (1, 8, 8))
    y[0, 0, 0] = 255
    for loss_fn in [attacks.cospgd_loss(model, y), attacks.segpgd_loss(model, y, n_step=5)]:
        x_adv = attacks.pgd(loss_fn, x, 4 / 255, 0.01, 3, random_start=True)
        assert torch.isfinite(loss_fn(x_adv, 3))


'''
Classification
'''
def test_cifar_staged_models_match_and_defend():
    from classification.sr_models import build_cifar_model, DefendedClassifier
    from classification.common import evaluate_defenses, cifar_attack_settings

    for arch in ['resnet18', 'wrn34']:
        staged = build_cifar_model(arch).eval()
        x = torch.rand(2, 3, 32, 32)
        with torch.no_grad():
            ref = staged.model(x)
            for split in staged.stage_names:
                assert torch.allclose(staged.decode(staged.encode(x, split), split), ref, atol=1e-4), (arch, split)
            out = DefendedClassifier(staged, 'sr', level=1).eval()(x)
            assert out.shape == ref.shape
            assert torch.allclose(DefendedClassifier(staged, 'sr', level=0)(x), ref, atol=1e-5)

    staged = build_cifar_model('resnet18').eval()
    defended = {
        'sr_d1': DefendedClassifier(staged, 'sr', level=1),
        'sr_d1_rot': DefendedClassifier(staged, 'sr', level=1, family='rotation', split='layer2'),
        'tte_d1': DefendedClassifier(staged, 'output_ensemble', level=1),
        'noise_sr': DefendedClassifier(staged, 'sr', level=1, feature_noise_sigma=0.1),
    }
    settings = cifar_attack_settings()
    settings = {'fgsm': settings['fgsm'], 'pgd': dict(settings['pgd20'], n_step=2), 'cw': dict(settings['cw'], n_step=2)}
    data = torch.utils.data.TensorDataset(torch.rand(4, 3, 32, 32), torch.randint(0, 10, (4,)))
    loader = torch.utils.data.DataLoader(data, batch_size=2)
    for adaptive in [False, True]:
        results = evaluate_defenses(staged, defended, loader, settings, torch.device('cpu'),
                                    adaptive=adaptive, log=lambda s: None, adv_loader=loader)
        assert results['n_sample'] == 4 and 'ensemble' in results['sr_d1'] and 'external' in results['tte_d1']


def test_checkpoint_loading_strips_module_prefix(tmp_path):
    from classification.models.cifar_resnet import ResNet18
    from classification.sr_models import build_cifar_model

    model = ResNet18()
    path = str(tmp_path / 'ckpt.pth')
    # DataParallel-style keys; nn.DataParallel itself would move the model to a GPU when one exists
    torch.save({'state_dict': {'module.' + k: v for k, v in model.state_dict().items()}}, path)
    staged = build_cifar_model('resnet18', path).eval()
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(staged(x), model.eval()(x), atol=1e-5)


def test_torchvision_resnet50_splits():
    import torchvision
    from classification.sr_models import staged_torchvision_resnet, DefendedClassifier

    model = torchvision.models.resnet50(weights=None).eval()
    staged = staged_torchvision_resnet(model).eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        ref = model(staged.normalize(x))
        for split in staged.stage_names:
            assert torch.allclose(staged.decode(staged.encode(x, split), split), ref, atol=1e-4)
        assert DefendedClassifier(staged, 'sr', level=1, split='layer2')(x).shape == (1, 1000)


@pytest.mark.skipif(not _has('timm'), reason='timm not installed')
def test_timm_vit_and_mixer_splits():
    import timm
    from classification.sr_models import staged_timm_vit, staged_timm_mixer, DefendedClassifier

    vit = timm.create_model('vit_tiny_patch16_224', pretrained=False).eval()
    staged = staged_timm_vit(vit).eval()
    x = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        ref = vit(staged.normalize(x))
        for split in ['embed', 'block_05', 'last']:
            assert torch.allclose(staged.decode(staged.encode(x, split), split), ref, atol=1e-4)
        assert torch.allclose(DefendedClassifier(staged, 'sr', level=0)(x), ref, atol=1e-4)
        assert DefendedClassifier(staged, 'sr', level=1, split='block_05', chunk_size=3)(x).shape == ref.shape

    mixer = timm.create_model('mixer_s32_224', pretrained=False).eval()
    staged = staged_timm_mixer(mixer).eval()
    with torch.no_grad():
        ref = mixer(staged.normalize(x))
        assert torch.allclose(staged(x), ref, atol=1e-4)
        assert DefendedClassifier(staged, 'sr', level=1)(x).shape == ref.shape


'''
Dense prediction
'''
def test_raft_feature_encoder_sr_and_output_ensemble():
    import torchvision.models.optical_flow as of

    raft = of.raft_small(weights=None).eval()
    image1, image2 = torch.rand(1, 3, 128, 128), torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        base = raft(image1, image2, num_flow_updates=2)[-1]
        install_wrapper(raft, 'feature_encoder', lambda enc: StochasticResonance(enc, translation_set(1)))
        defended = raft(image1, image2, num_flow_updates=2)[-1]
        remove_wrapper(raft, 'feature_encoder')
        assert torch.equal(raft(image1, image2, num_flow_updates=2)[-1], base)
        ensemble = OutputEnsemble(lambda a, b: raft(a, b, num_flow_updates=2)[-1], translation_set(1))(image1, image2)
    assert defended.shape == base.shape == ensemble.shape == (1, 2, 128, 128)

    install_wrapper(raft, 'feature_encoder', lambda enc: StochasticResonance(enc, translation_set(1)))
    x = image1.clone().requires_grad_(True)
    grad, = torch.autograd.grad(raft(x, image2, num_flow_updates=1)[-1].abs().mean(), x)
    remove_wrapper(raft, 'feature_encoder')
    assert grad.abs().sum() > 0


@pytest.mark.skipif(not _has('transformers'), reason='transformers not installed')
def test_segformer_encoder_sr():
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    model = SegformerForSemanticSegmentation(SegformerConfig(num_labels=19)).eval()

    def encoder(z):
        return tuple(model.segformer(z, output_hidden_states=True, return_dict=True).hidden_states)

    x = torch.rand(1, 3, 64, 128)
    with torch.no_grad():
        ref = model.decode_head(list(encoder(x)))
        out = model.decode_head(list(StochasticResonance(encoder, translation_set(1))(x)))
    assert out.shape == ref.shape == (1, 19, 16, 32)


def test_dinov2_linear_head_and_loader():
    from depth.dinov2_depth import LinearDepthHead, DinoV2Depth

    head = LinearDepthHead(embed_dim=8, max_depth=10.0)
    depth = head(torch.randn(2, 8, 4, 6), torch.randn(2, 8))
    assert depth.shape == (2, 1, 16, 24) and depth.min() >= 0.001 and depth.max() <= 10.0

    class FakeBackbone(nn.Module):
        patch_size, embed_dim = 14, 8

        def __init__(self):
            super().__init__()
            self.proj = nn.Conv2d(3, 8, 14, stride=14)

        def get_intermediate_layers(self, x, n, reshape, return_class_token, norm):
            f = self.proj(x)
            return ((f, f.mean(dim=(2, 3))),)

    original = torch.hub.load
    torch.hub.load = lambda *a, **k: FakeBackbone()
    try:
        state = {'state_dict': {'decode_head.conv_depth.weight': torch.randn(256, 16, 1, 1),
                                'decode_head.conv_depth.bias': torch.randn(256)}}
        path = os.path.join(os.path.dirname(__file__), '_fake_head.pth')
        torch.save(state, path)
        model = DinoV2Depth('dinov2_vitb14', head_path=path).eval()
        os.remove(path)
    finally:
        torch.hub.load = original

    x = torch.rand(1, 3, 60, 80)
    with torch.no_grad():
        base = model(x)
        model.encoder_wrapper = lambda enc: StochasticResonance(enc, translation_set(1))
        defended = model(x)
    assert base.shape == defended.shape == (1, 1, 60, 80)


@pytest.mark.skipif(not _has('transformers'), reason='transformers not installed')
def test_clip_encoder_matches_hf_and_sr_runs():
    from transformers import CLIPConfig, CLIPModel
    from vlm.clip_sr import CLIPImageEncoder, projected_features

    config = CLIPConfig(
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
                           image_size=64, patch_size=16),
        projection_dim=16)
    model = CLIPModel(config).eval()
    encoder = CLIPImageEncoder(model, level=0).eval()
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        ref = F.normalize(projected_features(model.get_image_features(pixel_values=encoder.normalize(x))), dim=-1)
        assert torch.allclose(encoder(x), ref, atol=1e-5)
        encoder.level = 1
        assert encoder(x).shape == ref.shape

    xg = x.clone().requires_grad_(True)
    grad, = torch.autograd.grad(encoder(xg).sum(), xg)
    assert grad.abs().sum() > 0


def test_stereo_psmnet_defenses():
    '''PSMNet with random weights: every defense runs, removal restores the baseline, gradients flow'''
    import tempfile

    stereo_dir = os.path.join(ROOT, 'stereo')
    cwd = os.getcwd()
    os.chdir(stereo_dir)
    sys.path.insert(0, os.path.join(stereo_dir, 'src'))
    sys.path.insert(0, stereo_dir)
    if 'skimage' not in sys.modules:
        skimage = types.ModuleType('skimage')
        util = types.ModuleType('skimage.util')
        util.random_noise = None
        sys.modules['skimage'], sys.modules['skimage.util'] = skimage, util
    try:
        from stereo_model import StereoModel
        from external_src.PSMNet.models import stackhourglass

        path = os.path.join(tempfile.mkdtemp(), 'psmnet.tar')
        state = {'module.' + k: v for k, v in stackhourglass(192).state_dict().items()}
        torch.save({'state_dict': state}, path)

        model = StereoModel('psmnet', device=torch.device('cpu'))
        model.restore_model(path)
        model.eval()

        image0, image1 = torch.rand(1, 3, 256, 256), torch.rand(1, 3, 256, 256)
        with torch.no_grad():
            base = model.forward(image0, image1)
            for method, kw in [('stochastic_resonance', dict(sr_d_x=1, sr_d_y=1)),
                               ('stochastic_resonance', dict(sr_d_x=1, sr_d_y=1, sr_boundary='valid', sr_chunk_size=3)),
                               ('randomized_smoothing', dict(n_sample_smoothing=2)),
                               ('latent_smoothing', dict(n_sample_smoothing=2))]:
                model.set_defense(method, **kw)
                out = model.forward(image0, image1)
                assert out.shape == base.shape and torch.isfinite(out).all()
            model.set_defense('none')
            assert torch.equal(model.forward(image0, image1), base)

        model.set_defense('stochastic_resonance', sr_d_x=1, sr_d_y=1)
        i0 = image0.clone().requires_grad_(True)
        model.compute_loss(i0, image1, torch.rand(1, 1, 256, 256) * 50).backward()
        assert i0.grad.abs().sum() > 0
    finally:
        os.chdir(cwd)


if __name__ == '__main__':
    import tempfile, pathlib, inspect

    failures = 0
    for name, func in list(globals().items()):
        if name.startswith('test_') and callable(func):
            try:
                if 'tmp_path' in inspect.signature(func).parameters:
                    func(pathlib.Path(tempfile.mkdtemp()))
                else:
                    func()
                print('PASS', name, flush=True)
            except pytest.skip.Exception as e:
                print('SKIP', name, e)
            except Exception as e:
                failures += 1
                print('FAIL', name, repr(e), flush=True)
    sys.exit(1 if failures else 0)


def _gpu():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return None


@pytest.mark.skipif(_gpu() is None, reason='no GPU')
def test_wrappers_run_on_gpu():
    '''Catches device mismatches (CPU buffers, unmoved wrappers) that CPU-only tests cannot'''
    from transformers import CLIPConfig, CLIPModel
    from vlm.clip_sr import CLIPImageEncoder
    from classification.sr_models import build_cifar_model, DefendedClassifier
    from sr import attacks

    device = _gpu()
    config = CLIPConfig(
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
                           image_size=64, patch_size=16),
        projection_dim=16)
    encoder = CLIPImageEncoder(CLIPModel(config).to(device).eval(), chunk_size=7).to(device).eval()
    x = torch.rand(2, 3, 64, 64, device=device)
    target = F.normalize(torch.randn(2, 16, device=device), dim=-1)
    for level in [0, 2]:
        encoder.level = level
        x_adv = attacks.pgd(lambda z, step: -(encoder(z) * target).sum(), x, 0.1, 0.02, 2)
        assert encoder(x_adv).device.type == device.type

    staged = build_cifar_model('resnet18').to(device).eval()
    defended = DefendedClassifier(staged, 'sr', level=2, split='layer4', chunk_size=7)
    x = torch.rand(2, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (2,), device=device)
    x_adv = attacks.pgd(attacks.cross_entropy_loss(staged, y), x, 8 / 255, 0.8 / 255, 2)
    assert defended(x_adv).shape == (2, 10)


@pytest.mark.parametrize('stride', [1, 2, 4, 8, 14])
@pytest.mark.parametrize('fill', ['zero', 'circular'])
def test_feature_resolution_alignment_matches_pixel_lattice(stride, fill):
    '''The feature-resolution fast path equals upsample -> invert -> average pool exactly'''
    from sr.core import StochasticResonance, make_transforms

    torch.manual_seed(0)
    encoder = nn.Sequential(nn.Conv2d(3, 6, kernel_size=stride, stride=stride), nn.Tanh())
    x = torch.rand(2, 3, 4 * stride, 6 * stride, requires_grad=True)
    cls = lambda z: (encoder(z), encoder(z).mean(dim=(2, 3)))   # spatial + vector outputs
    for level in [1, 3]:
        sr = StochasticResonance(cls, make_transforms(level), chunk_size=5, fill=fill)
        fast_map, fast_vec = sr(x)
        grad_fast, = torch.autograd.grad(fast_map.square().sum(), x)
        sr.use_feature_resolution = False
        slow_map, slow_vec = sr(x)
        grad_slow, = torch.autograd.grad(slow_map.square().sum(), x)
        assert torch.allclose(fast_map, slow_map, atol=1e-5)
        assert torch.allclose(fast_vec, slow_vec, atol=1e-6)
        assert torch.allclose(grad_fast, grad_slow, atol=1e-5)


def test_normalized_space_attack_equals_attack_on_normalized_input():
    from sr import attacks
    from sr.utils import Normalize, IMAGENET_MEAN, IMAGENET_STD

    torch.manual_seed(0)
    normalize = Normalize(IMAGENET_MEAN, IMAGENET_STD)
    net = nn.Sequential(nn.Conv2d(3, 4, 3), nn.Tanh(), nn.Flatten(), nn.LazyLinear(1))
    x = torch.rand(2, 3, 8, 8)
    net(normalize(x))

    epsilon, alpha, lo, hi = attacks.attack_budget(0.1, 0.02, 'normalized', IMAGENET_STD, x.device)
    x_adv = attacks.pgd(lambda z, step: net(normalize(z)).sum(), x, epsilon, alpha, 5, clip_min=lo, clip_max=hi)
    z_adv = attacks.pgd(lambda z, step: net(z).sum(), normalize(x), 0.1, 0.02, 5,
                        clip_min=-float('inf'), clip_max=float('inf'))
    assert torch.allclose(normalize(x_adv), z_adv, atol=1e-5)
    assert (normalize(x_adv) - normalize(x)).abs().max() <= 0.1 + 1e-5


def test_attacks_move_when_loss_is_minimal_at_the_clean_input():
    '''Error against the model's own clean prediction has zero gradient at x: init_noise fixes it'''
    from sr import attacks

    torch.manual_seed(0)
    net = nn.Conv2d(3, 2, 3, padding=1)
    x = torch.rand(1, 3, 16, 16)
    reference = net(x).detach()
    loss_fn = lambda z, step: torch.norm(net(z) - reference, dim=1).mean()
    for name in ['fgsm', 'pgd']:
        stuck = attacks.run_attack(name, loss_fn, x, 8 / 255, alpha=2 / 255, n_step=3)
        moved = attacks.run_attack(name, loss_fn, x, 8 / 255, alpha=2 / 255, n_step=3, init_noise=1e-3 * 8 / 255)
        assert torch.equal(stuck, x)
        assert loss_fn(moved, 0) > 0 and (moved - x).abs().max() <= 8 / 255 + 1e-6


def test_raw255_budget_equals_attack_on_0_255_images():
    from sr import attacks

    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 2, 3), nn.Tanh())
    x = torch.rand(1, 3, 8, 8)
    epsilon, alpha, lo, hi = attacks.attack_budget(8 / 255, 2 / 255, 'raw255', None, x.device)
    x_adv = attacks.pgd(lambda z, step: net(z).sum(), x, epsilon, alpha, 4, clip_min=lo, clip_max=hi)
    # The same attack written on 0-255 images, with the network rescaling internally
    y_adv = attacks.pgd(lambda z, step: net(z / 255).sum(), 255 * x, 8 / 255, 2 / 255, 4, clip_min=0, clip_max=255)
    assert torch.allclose(x_adv, y_adv / 255, atol=1e-6)


def test_alignment_variants():
    from sr.core import StochasticResonance, make_transforms, translate, ALIGNMENTS

    torch.manual_seed(0)
    x = torch.rand(2, 3, 32, 32, requires_grad=True)

    # Stride 1: every alignment is the exact inverse shift
    enc1 = nn.Conv2d(3, 4, 3, padding=1)
    ref = StochasticResonance(enc1, make_transforms(2))(x)
    for align in ALIGNMENTS:
        assert torch.allclose(StochasticResonance(enc1, make_transforms(2), align=align)(x), ref, atol=1e-5), align

    enc8 = nn.Conv2d(3, 4, 8, stride=8)
    transforms = make_transforms(3)
    # Stride 8, |shift| <= 3 pixels: rounding to whole cells gives no realignment at all
    plain = sum(enc8(g.apply(x)) for g in transforms) / len(transforms)
    assert torch.allclose(StochasticResonance(enc8, transforms, align='feature_nearest')(x), plain, atol=1e-5)
    # feature_integer shifts by (u, v) cells
    whole = sum(translate(enc8(g.apply(x)), -g.u, -g.v) for g in transforms) / len(transforms)
    assert torch.allclose(StochasticResonance(enc8, transforms, align='feature_integer')(x), whole, atol=1e-5)
    # bilinear: same shape, differentiable, different from lattice
    out = StochasticResonance(enc8, transforms, align='bilinear')(x)
    assert out.shape == plain.shape and not torch.allclose(out, StochasticResonance(enc8, transforms)(x))
    grad, = torch.autograd.grad(out.sum(), x)
    assert grad.abs().sum() > 0


def test_reference_cifar_sr_port():
    '''Port of the Table 1 code: d=0 is the plain network; quirks kept (sum, unaligned first member)'''
    from classification.sr_models import build_cifar_model, DefendedClassifier, reference_cifar_sr

    torch.manual_seed(0)
    staged = build_cifar_model('resnet18').eval()
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(DefendedClassifier(staged, 'sr_reference', level=0, split='layer4')(x), staged(x))
        encode = lambda z: staged.encode(z, 'layer4')
        summed = reference_cifar_sr(encode, x, 1)
        # Sum over 9 members: the total mass is 9x one member's (up to zero-filled borders)
        assert summed.abs().mean() > 4 * encode(x).abs().mean()
        assert DefendedClassifier(staged, 'sr_reference', level=1, split='layer4')(x).shape == (2, 10)
