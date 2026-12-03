#!/bin/bash
# Shared paths; override with environment variables.
export DATA=${DATA:-data}
export CKPT=${CKPT:-checkpoints}
export OUT=${OUT:-outputs}
export CIFAR10=${CIFAR10:-$DATA/cifar10}
export CIFAR10C=${CIFAR10C:-$DATA/CIFAR-10-C}
export IMAGENET_VAL=${IMAGENET_VAL:-$DATA/imagenet/val}
export DAVIS=${DAVIS:-$DATA/DAVIS}
export CITYSCAPES=${CITYSCAPES:-$DATA/cityscapes}
export NYU_LIST=${NYU_LIST:-$DATA/nyu/val_list.txt}
export DEVICE=${DEVICE:-cuda}
