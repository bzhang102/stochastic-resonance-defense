#!/bin/bash
# Table 5: NYU-V2 depth with DINOv2 ViT-B/14 and ViT-L/14 under PGD-10 (eps 8/255), with the budget
# measured on 0-255 images (--attack_space raw255) and evaluation inside the Eigen crop.
source "$(dirname "$0")/common.sh"
LEVEL=${LEVEL:-3}
for BACKBONE in dinov2_vitb14 dinov2_vitl14; do
    python depth/run_nyu.py --nyu_list $NYU_LIST --backbone $BACKBONE --sr_levels $LEVEL --attack_space raw255 --eigen_crop \
        --output_path $OUT/table5/$BACKBONE --device $DEVICE
done
