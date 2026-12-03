#!/bin/bash
# Table 7 (perturbation-term correlation), Table 8 (DINO embedding distance),
# Tables 9-10 (speed / memory), Table 14 (feature alignment, translation vs rotation).
source "$(dirname "$0")/common.sh"
python classification/analysis/perturbation_correlation.py --imagenet_val $IMAGENET_VAL --level 1 \
    --output_path $OUT/table7 --device $DEVICE
python classification/analysis/dino_embedding_distance.py --image_dir $IMAGENET_VAL --levels 0 1 2 3 4 \
    --output_path $OUT/table8 --device $DEVICE
python classification/analysis/benchmark.py --levels 0 1 2 3 --output_path $OUT/table9_10 --device $DEVICE
python classification/analysis/feature_alignment.py --imagenet_val $IMAGENET_VAL --level 1 \
    --output_path $OUT/table14 --device $DEVICE
