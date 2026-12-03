#!/bin/bash
# CIFAR-10 clean accuracy (Table 11) and CIFAR-10-C (Section 4.1) with a standard CIFAR ResNet-50.
source "$(dirname "$0")/common.sh"
[ -f $CKPT/cifar10/resnet50.pth ] || python classification/train_cifar.py --arch resnet50 \
    --data_dir $CIFAR10 --output_path $CKPT/cifar10/resnet50.pth --device $DEVICE
python classification/run_cifar10.py --arch resnet50 --checkpoint $CKPT/cifar10/resnet50.pth \
    --data_dir $CIFAR10 --split layer2 --sr_levels 2 3 --attacks \
    --output_path $OUT/table11/cifar10_resnet50 --device $DEVICE
python classification/run_cifar10c.py --checkpoint $CKPT/cifar10/resnet50.pth --data_dir $CIFAR10 \
    --cifar10c_dir $CIFAR10C --split layer2 --sr_levels 3 --output_path $OUT/cifar10c --device $DEVICE
