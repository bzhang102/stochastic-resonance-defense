#!/bin/bash
# Figure 2: robustness vs resonance level on CIFAR-10 (AT ResNet-18), non-adaptive and adaptive.
source "$(dirname "$0")/common.sh"
python classification/run_cifar10.py --arch resnet18 --checkpoint $CKPT/cifar10/at_resnet18.pth \
    --data_dir $CIFAR10 --defense sr_reference --sr_levels 1 2 3 4 --attacks fgsm pgd20 pgd100 cw \
    --output_path $OUT/fig2/non_adaptive --device $DEVICE
python classification/run_cifar10.py --arch resnet18 --checkpoint $CKPT/cifar10/at_resnet18.pth \
    --data_dir $CIFAR10 --defense sr_reference --sr_levels 1 2 3 4 --attacks fgsm pgd20 pgd100 cw --adaptive \
    --output_path $OUT/fig2/adaptive --device $DEVICE
