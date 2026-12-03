#!/bin/bash
# Reproduces Table 3 of "Test-Time Defense Against Adversarial Attacks via Stochastic
# Resonance of Latent Ensembles" (stereo matching, PSMNet on KITTI 2015).
#
# Prerequisite: generate the (non-adaptive) perturbations first with
#   bash bash/run_perturb_fgsm_psmnet.sh
#   bash bash/run_perturb_ifgsm_psmnet.sh
# Then evaluate every attack against: no defense, latent smoothing, randomized smoothing,
# and stochastic resonance with d = 1, 2.

export CUDA_VISIBLE_DEVICES=0

IMAGE0=testing/kitti_scene_flow_test_image0.txt
IMAGE1=testing/kitti_scene_flow_test_image1.txt
GROUND_TRUTH=testing/kitti_scene_flow_test_disparity.txt
RESTORE_PATH=pretrained_models/PSMNet/pretrained_model_KITTI2015.tar

ATTACKS=(
    perturb_models/psmnet/fgsm/both_norm2e2
    perturb_models/psmnet/fgsm/both_norm1e2
    perturb_models/psmnet/fgsm/both_norm5e3
    perturb_models/psmnet/fgsm/both_norm2e3
    perturb_models/psmnet/ifgsm/both_norm2e2_lr2e3
    perturb_models/psmnet/ifgsm/both_norm1e2_lr25e4
    perturb_models/psmnet/ifgsm/both_norm5e3_lr125e4
    perturb_models/psmnet/ifgsm/both_norm2e3_lr5e5
)

run_defense() {
    ATTACK=$1
    NAME=$2
    shift 2
    python src/run_defense.py \
    --image0_path $IMAGE0 \
    --image1_path $IMAGE1 \
    --ground_truth_path $GROUND_TRUTH \
    --noise0_dirpath $ATTACK/noise0_output \
    --noise1_dirpath $ATTACK/noise1_output \
    --n_height 256 \
    --n_width 640 \
    --stereo_method psmnet \
    --stereo_model_restore_path $RESTORE_PATH \
    --output_path $ATTACK/defense/$NAME \
    --device gpu \
    "$@"
}

for ATTACK in "${ATTACKS[@]}"; do
    # Stochastic resonance (ours): N = (2d+1)^2 translations
    run_defense $ATTACK sr_d1 --defense_method stochastic_resonance --sr_level 1
    run_defense $ATTACK sr_d2 --defense_method stochastic_resonance --sr_level 2

    # Baselines (noise levels are not specified in the paper; tune as needed)
    run_defense $ATTACK latent_smoothing --defense_method latent_smoothing \
        --n_sample_smoothing 8 --sigma_smoothing 0.1
    run_defense $ATTACK randomized_smoothing --defense_method randomized_smoothing \
        --n_sample_smoothing 8 --sigma_smoothing 0.02
done

python src/summarize_defense.py \
--results_dirpath perturb_models/psmnet \
--output_path perturb_models/psmnet/defense_summary.txt
