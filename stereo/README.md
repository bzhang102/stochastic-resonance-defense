# Stereo matching (Table 3)

Stereo experiments for *Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles* (NeurIPS 2026): PSMNet on KITTI 2015. **Run every command in this file from the `stereo/` directory.**

This code builds on [Stereopagnosia](https://github.com/alexklwong/stereopagnosia) (Wong et al., AAAI 2021), reusing its KITTI pipeline, pretrained PSMNet and FGSM / I-FGSM attacks. SR is applied to PSMNet's feature extractor, separately for the left and right images, before the cost volume is built; the cost volume and 3D aggregation run once. The SR operator itself is the shared one in [`../sr/core.py`](../sr/core.py); see the [top-level README](../README.md) for its definition.

## What this directory adds

| File | Purpose |
|---|---|
| `src/stochastic_resonance.py` | Adapter around the shared `sr` package: builds the SR wrapper for a stereo feature extractor (`--sr_boundary zero/valid/reflect/replicate/circular`) and installs it on the network's `feature_extraction` without touching its state dict |
| `src/stereo_model.py` | `StereoModel.set_defense(...)`: `none`, `stochastic_resonance`, `randomized_smoothing`, `latent_smoothing`. Applies to `forward` and to `compute_loss`, so attacks can also differentiate through the defense |
| `src/run_defense.py`, `src/defense_main.py` | Evaluates a defense on clean images and on perturbations saved by `run_perturb_model.py`, and reports MAE / RMSE / D1-error plus Error Reduced (%) |
| `src/run_perturb_model.py` | New `--defense_method`/`--sr_level` flags for an **adaptive (worst-case) adversary** that attacks through the defense |
| `src/summarize_defense.py` | Collects `results.json` files into a Table 3-style summary |
| `bash/run_defense_psmnet.sh` | Reproduces Table 3 (PSMNet, FGSM and PGD/I-FGSM, $\epsilon\in\{0.02, 0.01, 0.005, 0.002\}$) |
| `bash/run_perturb_adaptive_sr_psmnet.sh` | Adaptive attacks against SR |
| `bash/run_defense_clean_psmnet.sh` | Clean performance with SR |

PSMNet was made device-agnostic (the hardcoded `.cuda()` calls were removed), so it can run on CPU.

## Setup

The stereo code pins an older environment than the rest of the repository (PSMNet requires it):

```
python3 -m venv sr-stereo-env && source sr-stereo-env/bin/activate
pip install opencv-python scipy scikit-learn scikit-image matplotlib future yacs pandas gdown
pip install numpy==1.16.4 gast==0.2.2
pip install Pillow==6.1.0 torch==1.2.0 torchvision==0.4.0 tensorboard==1.14.0
```

Link the KITTI 2012 (stereo flow) and KITTI 2015 (scene flow) datasets and build the file lists:

```
mkdir data
ln -s /path/to/kitti_stereo_flow/ data/kitti_stereo_flow
ln -s /path/to/kitti_scene_flow/ data/kitti_scene_flow
python setup/setup_dataset_kitti.py
```

Download the pretrained PSMNet weights to `pretrained_models/PSMNet/`:

```
python setup/setup_model_psmnet.py
```

## Reproducing Table 3

After setting up the environment, data and pretrained models (see below):

```
# 1. Craft perturbations against the undefended PSMNet (non-adaptive setting)
bash bash/run_perturb_fgsm_psmnet.sh
bash bash/run_perturb_ifgsm_psmnet.sh

# 2. Evaluate no defense / latent smoothing / randomized smoothing / SR (d = 1, 2)
bash bash/run_defense_psmnet.sh
cat perturb_models/psmnet/defense_summary.txt
```

To evaluate a single setting:
```
python src/run_defense.py \
--image0_path testing/kitti_scene_flow_test_image0.txt \
--image1_path testing/kitti_scene_flow_test_image1.txt \
--ground_truth_path testing/kitti_scene_flow_test_disparity.txt \
--noise0_dirpath perturb_models/psmnet/ifgsm/both_norm5e3_lr125e4/noise0_output \
--noise1_dirpath perturb_models/psmnet/ifgsm/both_norm5e3_lr125e4/noise1_output \
--n_height 256 \
--n_width 640 \
--stereo_method psmnet \
--stereo_model_restore_path pretrained_models/PSMNet/pretrained_model_KITTI2015.tar \
--defense_method stochastic_resonance \
--sr_level 2 \
--output_path perturb_models/psmnet/ifgsm/both_norm5e3_lr125e4/defense/sr_d2 \
--device gpu
```

Useful options:
* `--sr_level d` (or `--sr_d_x`, `--sr_d_y`) sets the translation radius. Cost is $(2d+1)^2$ feature-extractor passes per image.
* `--sr_chunk_size k` forwards only `k` translations at a time, to bound memory for large `d`.
* `--sr_boundary zero|valid`: `zero` (default, as in the paper) averages over all $N$ translations with zero fill. `valid` averages each location only over translations that did not zero-fill it (Appendix M).

Results for the paper's PSMNet setting (Table 3):

| Attack | $\epsilon$ | No Defense MAE | Ours (d=2) MAE | Error Reduced |
|---|---|---|---|---|
| FGSM | 0.02 | 14.83 | 9.22 | 37.82% |
| FGSM | 0.01 | 8.49 | 6.13 | 27.78% |
| PGD | 0.01 | 131.66 | 44.77 | 66.02% |
| PGD | 0.005 | 63.97 | 17.98 | 71.89% |

### Notes
* With `torch.nn.DataParallel`, run on a single visible GPU (as all scripts here do).

## Citation
```
@inproceedings{lao2026stochastic,
  title={Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles},
  author={Lao, Dong and Zhang, Yuxiang and Oskouie, Haniyeh Ehsani and Wu, Yangchao and Wong, Alex and Soatto, Stefano},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}

@inproceedings{wong2021stereopagnosia,
  title={Stereopagnosia: Fooling Stereo Networks with Adversarial Perturbations},
  author={Wong, Alex and Mundhra, Mukund and Soatto, Stefano},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={35},
  year={2021}
}
```

## License

This directory is derived from Stereopagnosia and is distributed under its academic, non-commercial license ([`LICENSE_stereopagnosia`](LICENSE_stereopagnosia)), not the MIT License that covers the rest of the repository. Files modified from Stereopagnosia carry a notice of the change. PSMNet in `external_src/PSMNet` is MIT-licensed. For commercial use of this directory, contact [UCLA TDG](https://tdg.ucla.edu).
