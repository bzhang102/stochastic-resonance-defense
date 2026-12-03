'''
Prepares the NYU-V2 evaluation split from the official labeled release.

Downloads (if needed) nyu_depth_v2_labeled.mat and splits.mat, writes the test images as
PNG and depths as .npy (meters), and a list file "<rgb> <depth>" for depth/run_nyu.py.
Use --list_subset to restrict to a custom list of indices (e.g. a 648-image subset).

Example:
    python depth/prepare_nyu.py --output_dir data/nyu
'''
import argparse, os, urllib.request
import numpy as np
from PIL import Image


LABELED_URL = 'http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat'
SPLITS_URL = 'http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat'


parser = argparse.ArgumentParser()
parser.add_argument('--output_dir', type=str, default='data/nyu')
parser.add_argument('--labeled_mat', type=str, default=None, help='Existing nyu_depth_v2_labeled.mat')
parser.add_argument('--splits_mat', type=str, default=None, help='Existing splits.mat')
parser.add_argument('--split', type=str, default='test', choices=['test', 'train'])
parser.add_argument('--list_subset', type=str, default=None,
    help='Optional text file with 0-based dataset indices to keep (one per line)')
args = parser.parse_args()


def fetch(url, path):
    if not os.path.exists(path):
        print('Downloading {} -> {}'.format(url, path), flush=True)
        urllib.request.urlretrieve(url, path)
    return path


if __name__ == '__main__':

    import h5py
    import scipy.io

    os.makedirs(args.output_dir, exist_ok=True)
    labeled = args.labeled_mat or fetch(LABELED_URL, os.path.join(args.output_dir, 'nyu_depth_v2_labeled.mat'))
    splits = args.splits_mat or fetch(SPLITS_URL, os.path.join(args.output_dir, 'splits.mat'))

    key = 'testNdxs' if args.split == 'test' else 'trainNdxs'
    indices = (scipy.io.loadmat(splits)[key].flatten() - 1).tolist()  # MATLAB 1-based

    if args.list_subset:
        with open(args.list_subset) as f:
            keep = {int(line) for line in f if line.strip()}
        indices = [i for i in indices if i in keep]

    image_dir = os.path.join(args.output_dir, args.split, 'rgb')
    depth_dir = os.path.join(args.output_dir, args.split, 'depth')
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    lines = []
    with h5py.File(labeled, 'r') as f:
        images = f['images']   # 1449 x 3 x 640 x 480 (stored transposed)
        depths = f['depths']   # 1449 x 640 x 480, meters
        for n, index in enumerate(indices):
            image = np.transpose(images[index], (2, 1, 0)).astype(np.uint8)   # 480 x 640 x 3
            depth = np.transpose(depths[index], (1, 0)).astype(np.float32)    # 480 x 640

            image_path = os.path.abspath(os.path.join(image_dir, '{:05d}.png'.format(index)))
            depth_path = os.path.abspath(os.path.join(depth_dir, '{:05d}.npy'.format(index)))
            Image.fromarray(image).save(image_path)
            np.save(depth_path, depth)
            lines.append('{} {}'.format(image_path, depth_path))

            if n % 100 == 0:
                print('{}/{}'.format(n, len(indices)), flush=True)

    list_path = os.path.join(args.output_dir, '{}_list.txt'.format(args.split))
    with open(list_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('Wrote {} pairs to {}'.format(len(lines), list_path))
