#!/bin/bash
# Table 15: MLP-Mixer on CIFAR-10.
source "$(dirname "$0")/common.sh"
python classification/run_mixer_cifar10.py --data_dir $CIFAR10 --attacks fgsm pgd10 --epsilons 2 4 8 \
    --sr_levels 1 2 3 --output_path $OUT/table15 --device $DEVICE
