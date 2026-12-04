#!/bin/bash
# Table 1: CIFAR-10, SR on top of AT / TRADES / MART, non-adaptive and worst-case (adaptive).
# --defense sr_reference is the exact SR code used for the paper (reproduces Table 1); use
# --defense sr for the method exactly as written in Section 3.
# Checkpoints: AT ResNet-18 (train with classification/train_cifar.py --adversarial),
# TRADES WRN-34-10 (github.com/yaodongyu/TRADES), MART ResNet-18 (github.com/YisenWang/MART).
source "$(dirname "$0")/common.sh"
LEVEL=${LEVEL:-3}

run() {  # arch checkpoint name
    python classification/run_cifar10.py --arch $1 --checkpoint $2 --data_dir $CIFAR10 \
        --defense sr_reference --sr_levels $LEVEL --attacks fgsm pgd20 pgd100 cw autoattack \
        --output_path $OUT/table1/$3 --device $DEVICE
}

run resnet18 $CKPT/cifar10/at_resnet18.pth at_resnet18
run wrn34 $CKPT/cifar10/trades_wrn34.pt trades_wrn34
run resnet18 $CKPT/cifar10/mart_resnet18.pth mart_resnet18

# Worst case: attacker differentiates through every SR forward pass
python classification/run_cifar10.py --arch resnet18 --checkpoint $CKPT/cifar10/at_resnet18.pth \
    --data_dir $CIFAR10 --defense sr_reference --sr_levels $LEVEL --attacks fgsm pgd20 pgd100 cw --adaptive \
    --output_path $OUT/table1/at_resnet18_worst_case --device $DEVICE
