'''
Small shared utilities.
'''
import json, os, random, time
import numpy as np
import torch


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def set_seed(seed=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name='auto'):
    '''
    auto: cuda if available, else mps, else cpu
    '''

    if name in ['gpu', 'cuda']:
        return torch.device('cuda')
    if name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(name)


class Normalize(torch.nn.Module):
    '''
    Per-channel normalization as a module, so attacks operate on [0, 1] images
    '''

    def __init__(self, mean, std):
        super(Normalize, self).__init__()
        self.register_buffer('mean', torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        # Follow the input's device and dtype, so wrappers that were never moved still work
        return (x - self.mean.to(x.device, x.dtype)) / self.std.to(x.device, x.dtype)


class Logger(object):
    '''
    Prints and appends to <output_path>/results.txt
    '''

    def __init__(self, output_path):
        os.makedirs(output_path, exist_ok=True)
        self.output_path = output_path
        self.path = os.path.join(output_path, 'results.txt')

    def __call__(self, s=''):
        print(s, flush=True)
        with open(self.path, 'a') as f:
            f.write(s + '\n')

    def dump_json(self, obj, name='results.json'):
        with open(os.path.join(self.output_path, name), 'w') as f:
            json.dump(obj, f, indent=2)


def error_reduced(no_defense, defended, clean=None):
    '''
    Percent of error removed by the defense.

    Without clean: (no_defense - defended) / no_defense (stereo, Table 3).
    With clean: recovery toward the clean value, (no_defense - defended) / (no_defense - clean)
    (accuracy recovery, depth Table 5, CLIP).
    '''

    if clean is None:
        return 100.0 * (no_defense - defended) / max(abs(no_defense), 1e-12)

    gap = no_defense - clean
    if abs(gap) < 1e-12:
        return 0.0
    return 100.0 * (no_defense - defended) / gap


class Timer(object):

    def __init__(self, device):
        self.device = device

    def __enter__(self):
        self.sync()
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.sync()
        self.elapsed = time.time() - self.start

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize()


def load_checkpoint(path_or_url):
    '''
    torch.load on CPU for a local path or URL. PyTorch >= 2.6 loads tensors-only by default;
    published checkpoints that also store metadata (e.g. mmcv heads) are loaded fully
    as a fallback, with a warning.
    '''

    import pickle
    import warnings

    def load(weights_only):
        kwargs = {} if weights_only is None else {'weights_only': weights_only}
        if path_or_url.startswith(('http://', 'https://')):
            return torch.hub.load_state_dict_from_url(path_or_url, map_location='cpu', **kwargs)
        return torch.load(path_or_url, map_location='cpu', **kwargs)

    try:
        return load(None)
    except (pickle.UnpicklingError, RuntimeError) as error:
        if 'weights_only' not in str(error) and 'Weights only' not in str(error):
            raise
        warnings.warn('{} contains non-tensor data; loading with weights_only=False'.format(path_or_url))
        return load(False)
