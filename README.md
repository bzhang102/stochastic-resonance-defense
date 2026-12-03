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
| `depth/` | DINOv2 ViT-B/14 and ViT-L/14 with the released NYU linear head (reimplemented without mmcv) |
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

## Implementation choices not specified in the paper

The paper leaves the following details open. Each is a command-line option, so it can be changed:

* **Where SR is applied.** CIFAR models: before the final linear layer (Appendix G). ImageNet ResNet-50: through residual block 2, the best setting in Table 12. ViT-S and MLP-Mixer: through all blocks, with CLS / prefix tokens averaged and the final norm and head run once (`--split block_k` to change). CLIP: second-to-last layer (Appendix J). DINOv2: the layer that feeds the depth head. RAFT: feature encoder only. SegFormer: all four encoder stages.
* **Zero fill.** Classification translates the [0, 1] image (zero = black). Stereo, flow, segmentation and depth translate the network's normalized input (zero = mean color). Appendix M shows that the boundary treatment changes results by less than 1 point.
* **Resonance level.** Table 1 does not state d. The scripts use `LEVEL=3` (Figure 2 sweeps 1–4).
* **ImageNet attack.** PGD-10 with step 2.5·ε/10, no random start, non-adaptive. Evaluated on a fixed 5,000-image subset of the validation set (`--n_sample_max -1` for all 50,000).
* **ViT-S weights.** timm `vit_small_patch16_224.augreg_in21k_ft_in1k`. The clean accuracy reported in Table 2 (72.9) suggests the paper used a different checkpoint.
* **MLP-Mixer.** timm `mixer_b16_224.goog_in21k_ft_in1k`, frozen. A linear head is trained for 10 epochs on 224×224 upsampled CIFAR images, and SR translations act on the 224 lattice. Attacks: FGSM and PGD-10.
* **Segmentation.** SegFormer-B0 evaluated at 512×1024. CosPGD / SegPGD with α = 0.01, 20 iterations and random start. Boundary mIoU counts ground-truth pixels within 5 px of a label change.
* **Depth.** The NYU head uses `max_depth = 10`, matching its training config (the DINOv2 hub builder hardcodes 80). No Eigen crop by default (`--eigen_crop`).
* **CLIP adversarial training.** 1 epoch, AdamW, learning rate 1e-5, with the same PGD as at evaluation, on COCO-Caption val instances 500 onward.
* **Optical flow.** RAFT-large (torchvision `C_T_SKHT_V2`) at 480×856 with 12 flow updates. EPE is measured against the clean, undefended prediction.
* **Stereo baselines.** Latent smoothing σ = 0.1 (relative to feature std) and randomized smoothing σ = 0.02, each with 8 samples.

### Not reimplemented

* **TTC, CSR and AOM** (CLIP defenses in Section 4.3). `vlm.clip_sr.CLIPImageEncoder.encode_image` is a drop-in SR image encoder for their codebases.
* **The feature-space attack of Ukita & Ohki (2023)** (Appendix L). Its adversarial examples can be evaluated with `--adv_inputs`. The feature-noise defense is `--feature_noise_sigma`.
* **Distracting Downpour weather perturbations.** Generate them with the authors' code, then evaluate with `--perturbed_root`.
* **FD, CAS, CIFS, FSR and TTE baseline rows of Table 1.** These come from the FSR codebase. An output-space ensemble in the spirit of TTE is available as `--defense output_ensemble`.

## Citation

```
@inproceedings{lao2026stochastic,
  title={Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles},
  author={Lao, Dong and Zhang, Yuxiang and Oskouie, Haniyeh Ehsani and Wu, Yangchao and Wong, Alex and Soatto, Stefano},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

The stereo code builds on Stereopagnosia (Wong, Mundhra and Soatto, AAAI 2021). The repository is distributed under the academic, non-commercial license in [`license`](license), inherited from that codebase.
