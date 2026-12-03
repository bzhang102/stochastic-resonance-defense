#!/bin/bash
# Table 12: ResNet-50 layer-wise ablation. Table 13: translations vs rotations. Table 9: accuracy vs d.
source "$(dirname "$0")/common.sh"
for SPLIT in stem layer1 layer2 layer3; do
    python classification/run_imagenet.py --arch tv_resnet50 --imagenet_val $IMAGENET_VAL \
        --split $SPLIT --sr_levels 3 --epsilons 8 4 2 1 \
        --output_path $OUT/table12/$SPLIT --device $DEVICE
done
for FAMILY in translation rotation; do
    python classification/run_imagenet.py --arch tv_resnet50 --imagenet_val $IMAGENET_VAL \
        --split layer2 --sr_levels 1 2 3 --sr_family $FAMILY --epsilons 8 4 2 1 \
        --output_path $OUT/table13/$FAMILY --device $DEVICE
done
