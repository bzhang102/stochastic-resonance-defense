# Stereo matching (Table 3)

> Part of the [stochastic resonance defense repository](../README.md), which evaluates SR as a test-time defense across all the paper's tasks. **Run every command in this file from the `stereo/` directory.** The SR implementation is shared with the other tasks (`../sr/core.py`); `src/stochastic_resonance.py` adapts it to the stereo networks.

Code for the stereo matching experiments in
*Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles* (NeurIPS 2026)

\[[arxiv](https://arxiv.org/abs/2510.03224)\] \[[project page](https://donglao.github.io/sr/)\]

Authors: Dong Lao, Yuxiang Zhang, Haniyeh Ehsani Oskouie, Yangchao Wu, Alex Wong, Stefano Soatto

This repository is built on [Stereopagnosia](https://github.com/alexklwong/stereopagnosia) (Wong et al., AAAI 2021). It reuses that repository's KITTI benchmark, pretrained stereo models, and FGSM / I-FGSM attacks, and adds stochastic resonance as a training-free test-time defense.

## About stochastic resonance

Stochastic resonance "combats noise with noise". It applies small integer-pixel translations $g_i$ to the input, encodes each translated image, aligns every feature map back to the reference frame, and averages:

$$\hat\phi(x) = \frac{1}{N}\sum_{i=1}^{N} A_{g_i}\big(\phi(g_i(x))\big),\qquad \{g_i\} = \{(u,v)\in\mathbb{Z}^2 : |u|\le d_x, |v|\le d_y\},\ N=(2d_x+1)(2d_y+1)$$

$A_g$ does three things: it upsamples the feature map to the input pixel lattice (nearest neighbor), applies the inverse integer translation there, and, after averaging, average-pools back to the feature resolution. For stereo, SR is applied to the feature extractor of the stereo network (before cost volume construction), separately for the left and right images. The cost volume and 3D aggregation run only once. No training or fine-tuning is needed.

## What this repository adds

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

PSMNet was also made device-agnostic (the hardcoded `.cuda()` calls were removed), so it can run on CPU.

## Reproducing Table 3 (stereo matching)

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

### Implementation notes
* Translations are exact pad-and-crop shifts on the pixel lattice, with zero fill. They are applied to the network input after the model's own normalization (i.e. "zero" is the dataset mean color), and they are differentiable.
* The wrapper is installed into the network instance's `__dict__`, so it works for submodules (PSMNet, DeepPruner) and methods (AANet) alike, and checkpoints keep their original keys. With `torch.nn.DataParallel`, run on a single visible GPU (as all scripts here do).
* Latent smoothing and randomized smoothing parameters are not specified in the paper. The defaults here (`--sigma_smoothing`, `--n_sample_smoothing`) are reasonable starting points and should be tuned.
* SR is wired generically into AANet and DeepPruner as well, but only PSMNet (the model used in the paper) has been run.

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

---

The sections below are from the original Stereopagnosia repository and still apply.

## Setting up your virtual environment <a name="setting-up-virtual-environment"></a>
```
virtualenv -p /usr/bin/python3 stereopagnosia-py3env
source stereopagnosia-py3env/bin/activate
pip install opencv-python scipy scikit-learn scikit-image matplotlib future yacs pandas gdown
pip install numpy==1.16.4 gast==0.2.2
pip install Pillow==6.1.0 torch==1.2.0 torchvision==0.4.0 tensorboard==1.14.0
```

In order to run the experiments for AANet, you will need to compile their deformable convolutions (deform_conv_cuda).

Because Ubuntu 20.04 ships with gcc8, you may have trouble compiling using their [instructions](https://github.com/alexklwong/stereopagnosia/tree/master/external_src/aanet#installation). 

For the ease of use, you can consider copying the binary that matches your system in 
```
external_src/aanet/nets/deform_conv/ubuntu1604
external_src/aanet/nets/deform_conv/ubuntu2004
```
into
```
external_src/aanet/nets/deform_conv
```
For example, when using Ubuntu 20.04 with python 3.7:
```
cp external_src/aanet/nets/deform_conv/ubuntu2004/deform_conv_cuda.cpython-37m-x86_64-linux-gnu.so external_src/aanet/nets/deform_conv
```

## Setting up your data directories <a name="setting-up-data-directories"></a>
Assuming you have the KITTI stereo flow (KITTI 2012) and KITTI scene flow (KITTI 2015) datasets:

```
mkdir data
ln -s /path/to/kitti_stereo_flow/ data/kitti_stereo_flow
ln -s /path/to/kitti_scene_flow/ data/kitti_scene_flow

python setup/setup_dataset_kitti.py
```

## Setting up pretrained models <a name="setting-up-pretrained-models"></a>
We have provided the implementations of AANet, DeepPruner and PSMNet in `external_src`. Each model can be accessed through their individual wrapper class (e.g. `src/aanet_model.py`, `src/deeppruner_model.py`, `src/psmnet_model.py`) or a unified wrapper `src/stereo_model.py`.

We have provided a setup script for each model that will download their pretrained models from their respective Google drives:

```
python setup/setup_model_aanet.py
python setup/setup_model_deeppruner.py
python setup/setup_model_psmnet.py
```

## Optimizing adversarial perturbations <a name="optimizing-targeted-adversarial-perturbations"></a>
You can run adversarial attacks against each model using `src/run_perturb_model.py`. The optimization process follows the following pipeline:

<p align="center">
    <img src="figures/overview.png" width="800">
</p>

For example, to attack PSMNet using FGSM:
```
python src/run_perturb_model.py \
--image0_path testing/kitti_scene_flow_image0.txt \
--image1_path testing/kitti_scene_flow_image1.txt \
--ground_truth_path testing/kitti_scene_flow_test_disparity.txt \
--n_height 256 \
--n_width 640 \
--output_norm 0.02 \
--perturb_method fgsm \
--perturb_mode both \
--stereo_method psmnet \
--stereo_model_restore_path pretrained_models/PSMNet/pretrained_model_KITTI2015.tar \
--output_path perturb_models/psmnet/fgsm/both_norm2e2 \
--device gpu
```

Additional examples of different attacks can be found in the `bash` directory.

To run FGSM on each stereo method:
```
bash bash/run_perturb_fgsm_aanet.sh
bash bash/run_perturb_fgsm_deeppruner.sh
bash bash/run_perturb_fgsm_psmnet.sh
```

To run I-FGSM on each stereo method:
```
bash bash/run_perturb_ifgsm_aanet.sh
bash bash/run_perturb_ifgsm_deeppruner.sh
bash bash/run_perturb_ifgsm_psmnet.sh
```

To run MI-FGSM on each stereo method:
```
bash bash/run_perturb_mifgsm_aanet.sh
bash bash/run_perturb_mifgsm_deeppruner.sh
bash bash/run_perturb_mifgsm_psmnet.sh
```

To run I-FGSM with diverse inputs on each stereo method:
```
bash bash/run_perturb_di2fgsm_aanet.sh
bash bash/run_perturb_di2ifgsm_deeppruner.sh
bash bash/run_perturb_di2ifgsm_psmnet.sh
```

To run MI-FGSM with diverse inputs on each stereo method:
```
bash bash/run_perturb_mdi2fgsm_aanet.sh
bash bash/run_perturb_mdi2ifgsm_deeppruner.sh
bash bash/run_perturb_mdi2ifgsm_psmnet.sh
```

## Transferring adversarial perturbations <a name="transferring-adversarial-perturbations"></a>
To transfer perturbations optimized for one network to another, you can run `src/run_transferability.py`.

For example, to transfer perturbations crafted for AANet using FGSM to DeepPruner:
```
python src/run_transferability.py \
--image0_path testing/kitti_scene_flow_image0.txt \
--image1_path testing/kitti_scene_flow_image1.txt \
--noise0_dirpath perturb_models/aanet/fgsm/both_norm2e2/noise0_output \
--noise1_dirpath perturb_models/aanet/fgsm/both_norm2e2/noise1_output \
--ground_truth_path testing/kitti_scene_flow_test_disparity.txt \
--n_height 256 \
--n_width 640 \
--stereo_method deeppruner \
--stereo_model_restore_path pretrained_models/DeepPruner/DeepPruner-best-kitti.tar \
--output_path perturb_models/aanet/fgsm/both_norm2e2/deeppruner \
--device gpu
```

Additional examples of different attacks can be found in the `bash` directory.

To run transfer perturbations optimized using FGSM:
```
bash bash/run_transfer_fgsm_aanet.sh
bash bash/run_transfer_fgsm_deeppruner.sh
bash bash/run_transfer_fgsm_psmnet.sh
```

To run transfer perturbations optimized using I-FGSM:
```
bash bash/run_transfer_ifgsm_aanet.sh
bash bash/run_transfer_ifgsm_deeppruner.sh
bash bash/run_transfer_ifgsm_psmnet.sh
```

To run transfer perturbations optimized using MI-FGSM:
```
bash bash/run_transfer_mifgsm_aanet.sh
bash bash/run_transfer_mifgsm_deeppruner.sh
bash bash/run_transfer_mifgsm_psmnet.sh
```

To run transfer perturbations optimized using I-FGSM with diverse inputs:
```
bash bash/run_transfer_di2fgsm_aanet.sh
bash bash/run_transfer_di2fgsm_deeppruner.sh
bash bash/run_transfer_di2fgsm_psmnet.sh
```

To run transfer perturbations optimized using MI-FGSM with diverse inputs:
```
bash bash/run_transfer_di2fgsm_aanet.sh
bash bash/run_transfer_di2fgsm_deeppruner.sh
bash bash/run_transfer_di2fgsm_psmnet.sh
```

## Ethical impact <a name="ethical-impact"></a>
As deep learning models are widely deployed for various tasks, adversarial examples have been treated as a threat to the security of such applications. While demonstrating that adversaries exist for stereo seems to add to this belief (since stereo is widely used in autonomous agents), we want to assure the reader that these perturbations cannot (and should not) cause harm outside of the academic setting. Cameras are not the only sensors on an autonomous agent, they are generally equipped with range sensors as well. Hence, corrupting the depth or disparity map will not cause the system to fail since it can still obtain depth information from other sources. Also, as mentioned in the paper, crafting these perturbations is computationally expensive and cannot be done in real time. Thus, we see little opportunities for negative ethical implications, but of course where there is a will there is a way.

More importantly, we see adversarial perturbations as a vehicle to develop better understanding of the behavior of black-box models. By identifying the input signals to which the output is most sensitive, we can ascertain properties of the map, as others have recently begun doing by using them to compute the curvature of the decision boundaries, and therefore the fragility of the networks and the reliability of their output.

What we want to stress in this work is that the mere existence of these perturbations tells us that there is a problem with the robustness of stereo networks. Therefore, we treat them as an opportunity to investigate and ultimately to improve stereo models. Our findings in the paper shed light on the benefits of harnessing adversarial examples and potential direction towards more robust representations.

## Related projects <a name="related-projects"></a>
You may also find the following projects useful:

- [Targeted Adversarial Perturbations for Monocular Depth Prediction][targeted_adversarial_perturbations_monocular_depth_prediction_github]: A method to fool monocular depth prediction methods into inferring a 3D scene of our choosing. The work is published in the Proceedings of Neural Information Processing Systems (NeurIPS) 2020.

- [VOID][void_github]: from *Unsupervised Depth Completion from Visual Inertial Odometry*. A dataset, developed by the authors, containing indoor and outdoor scenes with non-trivial 6 degrees of freedom. The dataset is published along with this work in the Robotics and Automation Letters (RA-L) 2020 and the International Conference on Robotics and Automation (ICRA) 2020.
- [XIVO][xivo_github]: The Visual-Inertial Odometry system developed at UCLA Vision Lab. This work is built on top of XIVO. The VOID dataset used by this work also leverages XIVO to obtain sparse points and camera poses.
- [GeoSup][geosup_github]: *Geo-Supervised Visual Depth Prediction*. A single image depth prediction method developed by the authors, published in the Robotics and Automation Letters (RA-L) 2019 and the International Conference on Robotics and Automation (ICRA) 2019. This work was awarded **Best Paper in Robot Vision** at ICRA 2019.

[targeted_adversarial_perturbations_monocular_depth_prediction_github]: https://github.com/alexklwong/targeted-adversarial-perturbations-monocular-depth
[void_github]: https://github.com/alexklwong/void-dataset
[xivo_github]: https://github.com/ucla-vision/xivo
[geosup_github]: https://github.com/feixh/GeoSup

## License and disclaimer <a name="license-disclaimer"></a>
This software is property of the UC Regents, and is provided free of charge for research purposes only. It comes with no warranties, expressed or implied, according to these [terms and conditions](license). For commercial use, please contact [UCLA TDG](https://tdg.ucla.edu).

## References
[1] I. Goodfellow, J. Shlens, C. Szegedy. Explaining and Harnessing Adversarial Examples. ICLR 2015.

[2] C. Xie, J. Wang, Z. Zhang, Y. Zhou, L. Xie, A. Yuille. Adversarial Examples for Semantic Segmentation and Object Detection. ICCV 2017.

[3] A. Wong, S Cicek, S. Soatto. Targeted Adversarial Perturbations for Monocular Depth Prediction. NeurIPS 2020.
