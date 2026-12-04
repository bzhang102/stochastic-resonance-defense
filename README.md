# Stochastic Resonance as a Test-Time Adversarial Defense

Code for *Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles* (NeurIPS 2026). The paper evaluates stochastic resonance (SR) as a training-free defense against adversarial attacks. This repository reproduces every experiment in it: attacks with and without the SR defense, compared against existing defenses, on image classification, stereo matching, optical flow, semantic segmentation, monocular depth and vision-language alignment. It covers both standard attacks and adaptive attackers that know about the defense.

\[[arxiv](https://arxiv.org/abs/2510.03224)\] \[[project page](https://donglao.github.io/sr/)\]

Authors: Dong Lao, Yuxiang Zhang, Haniyeh Ehsani Oskouie, Yangchao Wu, Alex Wong, Stefano Soatto

## The defense

SR "combats noise with noise": deliberate, harmless perturbations are used to cancel out the effect of adversarial ones. The input is perturbed by small integer-pixel translations $g_i$, each translated image is encoded, every feature map is mapped back to the reference frame, and the aligned maps are averaged:

$$\hat\phi(x) = \frac{1}{N}\sum_{i=1}^{N} A_{g_i}\big(\phi(g_i(x))\big),\qquad \{g_i\} = \{(u,v)\in\mathbb{Z}^2 : |u|,|v|\le d\},\quad N=(2d+1)^2$$

$A_g$ upsamples the feature map to the input pixel lattice (nearest neighbor) and applies the inverse integer translation there. After averaging, the result is average-pooled back to the feature resolution. The rest of the network runs once on the aggregated features. The defense needs no training, works with any architecture, and assumes nothing about the attack.

The defense is a single module, `sr.StochasticResonance(encoder, transforms)`. It wraps any encoder that returns a feature map, a feature pyramid (list or tuple), or token maps with CLS tokens (non-spatial outputs are averaged across transforms):

```python
from sr import StochasticResonance, make_transforms

sr_encoder = StochasticResonance(encoder, make_transforms(level=2))   # 25 translations
logits = head(sr_encoder(images))                                     # images in [0, 1]
```

## Repository layout

| Path | Contents |
|---|---|
| `sr/` | Task-agnostic core. `core.py`: translations, rotations, boundary fill modes, `StochasticResonance`, `OutputEnsemble` (output-space baseline), `LatentNoise`, and a helper that installs a wrapper on a network attribute without changing its state dict. `attacks.py`: FGSM / PGD, plus C&W, CosPGD and SegPGD losses. `utils.py` |
| `classification/` | CIFAR-10 (AT / TRADES / MART, adaptive and non-adaptive), ImageNet (ViT-S, ResNet-50 layer and rotation ablations), MLP-Mixer, CIFAR-10-C, training scripts, and `analysis/` (Tables 7, 8, 9, 10, 14) |
| `stereo/` | PSMNet on KITTI, built on [Stereopagnosia](https://github.com/alexklwong/stereopagnosia). See [`stereo/README.md`](stereo/README.md) |
| `optical_flow/` | RAFT on DAVIS (PGD / FGSM, output-space ensemble baseline, adverse weather) |
| `segmentation/` | SegFormer on Cityscapes (CosPGD / SegPGD, mIoU and boundary mIoU) |
| `depth/` | DINOv2 ViT-B/14 and ViT-L/14 with the released NYU linear head |
| `vlm/` | CLIP ViT-L/14-336 alignment on COCO-Caption (+ adversarial training baseline), CLIP ViT-B/32 zero-shot ImageNet |
| `scripts/` | One script per table or figure, plus `run_all.sh` |
| `tests/` | Tests with small random models, covering the core, the attacks and every task integration |

## Installation

```
python -m venv sr-env && source sr-env/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/fra31/auto-attack    # only for AutoAttack in Table 1
python -m pytest tests -q                               # checks the installation (~2 min on CPU)
```

The stereo experiment pins its own older environment; see [`stereo/README.md`](stereo/README.md).

## Reproducing the paper

Run scripts from the repository root. Data and checkpoint locations come from environment variables defined in `scripts/common.sh` (`DATA`, `CKPT`, `OUT`, `CIFAR10`, `IMAGENET_VAL`, `DAVIS`, `CITYSCAPES`, `NYU_LIST`, `DEVICE`). By default they point to `data/`, `checkpoints/` and `outputs/`. Each run writes `results.txt` (log and final table) and `results.json` to its output directory.

| Paper | Script | Model / data |
|---|---|---|
| Table 1 | `scripts/table1_cifar10.sh` | CIFAR-10; AT ResNet-18, TRADES WRN-34-10, MART ResNet-18; FGSM, PGD-20, PGD-100, C&W, Ensemble, AutoAttack; worst-case with `--adaptive` |
| Figure 2 | `scripts/fig2_cifar10_levels.sh` | AT ResNet-18, d = 1–4 |
| Table 2 | `scripts/table2_imagenet_vit.sh` | ImageNet, ViT-S/16, PGD at ε ∈ {8,4,2,1}/255 |
| Tables 9, 12, 13 | `scripts/table12_13_imagenet_resnet50.sh` | ImageNet ResNet-50: SR through stem / block 1–3; translations vs rotations |
| Tables 7, 8, 9, 10, 14 | `scripts/analysis.sh` | Correlation of aligned perturbation terms (ViT-S, adaptive PGD-100); DINO embedding distance; speed and memory; feature alignment |
| Table 11, CIFAR-10-C | `scripts/table11_cifar10c.sh` | CIFAR ResNet-50 (trained by the script), SR through block 2 |
| Table 15 | `scripts/table15_mixer.sh` | MLP-Mixer-B/16 with a CIFAR-10 linear head |
| Table 3, Figure 3 | `scripts/table3_stereo.sh` | PSMNet, KITTI 2015, FGSM / I-FGSM, latent and randomized smoothing baselines |
| Figures 4, 5, weather | `scripts/fig4_5_optical_flow.sh` | RAFT, DAVIS, ε = 10/256 |
| Table 4 | `scripts/table4_segmentation.sh` | Cityscapes, CosPGD / SegPGD at ε ∈ {2,4,8}/255 |
| Table 5 | `scripts/table5_depth.sh` | NYU-V2, DINOv2 ViT-B/14 and ViT-L/14, PGD-10 at ε = 8/255 |
| Table 6, zero-shot | `scripts/table6_vlm.sh` | CLIP ViT-L/14-336 on COCO-Caption; adversarial training; CLIP ViT-B/32 zero-shot ImageNet |
| Appendices L, M | `scripts/appendix_l_m.sh` | Feature-space defense + SR; boundary handling |

Table 1 and Figure 2 use `--defense sr_reference`, the exact SR code with which the paper's CIFAR-10 results were produced. `--defense sr` (the default elsewhere) implements the operator exactly as written above. Table 6 measures the PGD budget on the normalized CLIP input (`--attack_space normalized`), and Table 5 on 0–255 images with evaluation inside the Eigen crop (`--attack_space raw255 --eigen_crop`).

### Verified results

Table 1, MART ResNet-18 on the full CIFAR-10 test set (non-adaptive, ε = 8/255, d = 3), rerun from this repository on a Colab L4 with [`notebooks/table1_mart_reference.ipynb`](notebooks/table1_mart_reference.ipynb):

| | Natural | FGSM | PGD-20 | PGD-100 | C&W | Ensemble |
|---|---|---|---|---|---|---|
| No defense (this repository) | 83.07 | 60.23 | 54.10 | 52.89 | 49.61 | 48.97 |
| No defense (paper) | 83.07 | 60.21 | 54.14 | 52.90 | 49.62 | 48.95 |
| + SR (this repository) | 82.70 | 62.62 | 59.00 | 58.10 | 55.48 | 54.59 |
| + SR (paper) | 82.70 | 62.62 | 59.03 | 58.13 | 55.51 | 54.61 |

Differences of at most 0.04 points (4 of 10,000 images) come from nondeterministic GPU kernels in the iterative attacks.

### Google Colab

[`notebooks/table1_mart_reference.ipynb`](notebooks/table1_mart_reference.ipynb) reproduces the MART row of Table 1 in about 30 minutes on an L4 ([open in Colab](https://colab.research.google.com/github/bzhang102/stochastic-resonance-defense/blob/main/notebooks/table1_mart_reference.ipynb)).

[`notebooks/colab_validation.ipynb`](notebooks/colab_validation.ipynb) runs the experiments that need no dataset registration (Tables 1, 5, 6, 9, 10, 15 and Figures 4-5) on a single Colab GPU (A100, L4 or T4), stores results in Google Drive, resumes after disconnects, and prints each result next to the paper's numbers.

### Common options

Every runner accepts the same SR options (see `sr.add_sr_arguments`):

* `--sr_levels 1 2 3`: evaluates several resonance levels in one run. N = (2d+1)² transforms; `0` disables SR.
* `--sr_family translation|rotation`, `--sr_rotation_step`: purposeful perturbations (Appendix E.2).
* `--sr_fill zero|reflect|replicate|circular`, `--sr_aggregation mean|valid`: boundary handling (Appendix M).
* `--sr_chunk_size k`: forwards only k transforms at a time, to bound memory.
* `--adaptive`: worst-case adversary. Attacks are crafted through every SR forward pass. Without it (the default), attacks are crafted against the undefended model and then evaluated with SR.

### Data

| Dataset | Expected layout |
|---|---|
| CIFAR-10 | downloaded automatically by torchvision to `$CIFAR10` |
| CIFAR-10-C | `$CIFAR10C/<corruption>.npy`, `labels.npy` ([Hendrycks & Dietterich](https://zenodo.org/record/2535967)) |
| ImageNet | validation set in ImageFolder layout (`val/<wnid>/*.JPEG`) |
| KITTI 2012 / 2015 | see `stereo/README.md` |
| DAVIS 2017 | `$DAVIS/JPEGImages/480p/<sequence>/*.jpg` |
| Cityscapes | `$CITYSCAPES/leftImg8bit/val/...`, `$CITYSCAPES/gtFine/val/..._gtFine_labelIds.png` |
| NYU-V2 | a list file with one `<rgb> <depth>` pair per line; depth as `.npy` (meters) or 16-bit `.png` (millimeters, `--depth_png_scale 1000`) |
| COCO-Caption | downloaded from Hugging Face (`lmms-lab/COCO-Caption`, `val` split) |

### Checkpoints

| Model | Source |
|---|---|
| TRADES WRN-34-10 | [TRADES release](https://github.com/yaodongyu/TRADES) (`model_cifar_wrn.pt`) |
| MART ResNet-18 | [MART release](https://github.com/YisenWang/MART) |
| AT ResNet-18 | no public release; train with `python classification/train_cifar.py --arch resnet18 --adversarial` |
| CIFAR ResNet-50 | `python classification/train_cifar.py --arch resnet50` |
| ViT-S, MLP-Mixer | timm, downloaded automatically |
| ResNet-50 (ImageNet), RAFT | torchvision, downloaded automatically |
| SegFormer | Hugging Face, `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` |
| DINOv2 + NYU linear head | torch hub / dl.fbaipublicfiles.com, downloaded automatically |
| CLIP | Hugging Face `openai/clip-vit-large-patch14-336`, `openai/clip-vit-base-patch32` |
| PSMNet | `stereo/setup/setup_model_psmnet.py` |

## Citation

```
@inproceedings{lao2026stochastic,
  title={Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles},
  author={Lao, Dong and Zhang, Yuxiang and Oskouie, Haniyeh Ehsani and Wu, Yangchao and Wong, Alex and Soatto, Stefano},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

The stereo code builds on Stereopagnosia (Wong, Mundhra and Soatto, AAAI 2021). The repository is distributed under the MIT License in [`LICENSE`](LICENSE), except for the `stereo/` directory, which stays under Stereopagnosia's academic, non-commercial license, kept in [`stereo/LICENSE_stereopagnosia`](stereo/LICENSE_stereopagnosia); files modified from it carry a notice. Third-party stereo networks in `stereo/external_src` keep their own licenses (PSMNet: MIT; AANet, DeepPruner: Apache 2.0).
