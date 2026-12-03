#!/bin/bash
# Clean performance with and without stochastic resonance (no attack).

export CUDA_VISIBLE_DEVICES=0

for SR_LEVEL in 1 2 3; do
python src/run_defense.py \
--image0_path testing/kitti_scene_flow_test_image0.txt \
--image1_path testing/kitti_scene_flow_test_image1.txt \
--ground_truth_path testing/kitti_scene_flow_test_disparity.txt \
--n_height 256 \
--n_width 640 \
--stereo_method psmnet \
--stereo_model_restore_path pretrained_models/PSMNet/pretrained_model_KITTI2015.tar \
--defense_method stochastic_resonance \
--sr_level $SR_LEVEL \
--output_path defense_models/psmnet/clean/sr_d$SR_LEVEL \
--device gpu
done
