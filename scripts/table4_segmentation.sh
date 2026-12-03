#!/bin/bash
# Table 4: Cityscapes under CosPGD / SegPGD.
source "$(dirname "$0")/common.sh"
python segmentation/run_cityscapes.py --cityscapes_root $CITYSCAPES --attacks cospgd segpgd \
    --epsilons 2 4 8 --sr_levels 1 2 3 --output_path $OUT/table4 --device $DEVICE
