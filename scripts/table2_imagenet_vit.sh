#!/bin/bash
# Table 2 (and ImageNet clean accuracy, Table 11): ViT-S on ImageNet, PGD at eps 8/4/2/1 / 255.
source "$(dirname "$0")/common.sh"
python classification/run_imagenet.py --arch vit_small_patch16_224.augreg_in21k_ft_in1k \
    --imagenet_val $IMAGENET_VAL --attack pgd10 --epsilons 8 4 2 1 --sr_levels 1 2 3 \
    --output_path $OUT/table2/vit_s --device $DEVICE
