#!/bin/bash
# Table 5: NYU-V2 depth with DINOv2 ViT-B/14 and ViT-L/14 under PGD-10 (eps 8/255).
source "$(dirname "$0")/common.sh"
LEVEL=${LEVEL:-3}
for BACKBONE in dinov2_vitb14 dinov2_vitl14; do
    python depth/run_nyu.py --nyu_list $NYU_LIST --backbone $BACKBONE --sr_levels $LEVEL \
        --output_path $OUT/table5/$BACKBONE --device $DEVICE
done
