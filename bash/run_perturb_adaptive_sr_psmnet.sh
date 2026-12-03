#!/bin/bash
# Worst-case (adaptive) adversary: perturbations are optimized by differentiating through
# every stochastic resonance forward pass. Attack outputs and metrics already include SR.
# Note: memory grows with the number of translations (2d+1)^2 since all branches are
# kept in the autograd graph.

export CUDA_VISIBLE_DEVICES=0

for SR_LEVEL in 1 2; do

python src/run_perturb_model.py \
--image0_path testing/kitti_scene_flow_test_image0.txt \
--image1_path testing/kitti_scene_flow_test_image1.txt \
--ground_truth_path testing/kitti_scene_flow_test_disparity.txt \
--n_height 256 \
--n_width 640 \
--output_norm 0.02 \
--perturb_method fgsm \
--perturb_mode both \
--stereo_method psmnet \
--stereo_model_restore_path pretrained_models/PSMNet/pretrained_model_KITTI2015.tar \
--defense_method stochastic_resonance \
--sr_level $SR_LEVEL \
--output_path perturb_models/psmnet_adaptive_sr_d$SR_LEVEL/fgsm/both_norm2e2 \
--device gpu

python src/run_perturb_model.py \
--image0_path testing/kitti_scene_flow_test_image0.txt \
--image1_path testing/kitti_scene_flow_test_image1.txt \
--ground_truth_path testing/kitti_scene_flow_test_disparity.txt \
--n_height 256 \
--n_width 640 \
--output_norm 0.005 \
--perturb_method ifgsm \
--perturb_mode both \
--n_step 40 \
--learning_rate 1.25e-4 \
--stereo_method psmnet \
--stereo_model_restore_path pretrained_models/PSMNet/pretrained_model_KITTI2015.tar \
--defense_method stochastic_resonance \
--sr_level $SR_LEVEL \
--output_path perturb_models/psmnet_adaptive_sr_d$SR_LEVEL/ifgsm/both_norm5e3_lr125e4 \
--device gpu

done
