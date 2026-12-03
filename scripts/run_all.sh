#!/bin/bash
# Runs every experiment in the paper. Run from the repository root.
set -e
cd "$(dirname "$0")/.."
for SCRIPT in table1_cifar10 fig2_cifar10_levels table2_imagenet_vit table12_13_imagenet_resnet50 analysis \
              table11_cifar10c table15_mixer table3_stereo fig4_5_optical_flow table4_segmentation \
              table5_depth table6_vlm appendix_l_m; do
    echo "=== $SCRIPT ==="
    bash scripts/$SCRIPT.sh
done
