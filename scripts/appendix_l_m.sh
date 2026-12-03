#!/bin/bash
# Appendix M: boundary handling (AT ResNet-18, PGD-100). Appendix L: feature-space defense + SR.
source "$(dirname "$0")/common.sh"
LEVEL=${LEVEL:-3}
for FILL in zero reflect replicate circular; do
    python classification/run_cifar10.py --arch resnet18 --checkpoint $CKPT/cifar10/at_resnet18.pth \
        --data_dir $CIFAR10 --sr_levels $LEVEL --sr_fill $FILL --attacks pgd100 \
        --output_path $OUT/appendix_m/$FILL --device $DEVICE
done
python classification/run_cifar10.py --arch resnet18 --checkpoint $CKPT/cifar10/at_resnet18.pth \
    --data_dir $CIFAR10 --sr_levels $LEVEL --sr_aggregation valid --attacks pgd100 \
    --output_path $OUT/appendix_m/valid_masking --device $DEVICE

# Appendix L: generate feature-space adversarial examples with the code of Ukita & Ohki (2023),
# save them as torch.save({'x': N x 3 x 32 x 32 in [0, 1], 'y': N}) in test-set order, then:
if [ -f $DATA/feature_space_adv.pt ]; then
    python classification/run_cifar10.py --arch resnet18 --checkpoint $CKPT/cifar10/standard_resnet18.pth \
        --data_dir $CIFAR10 --sr_levels $LEVEL --attacks --adv_inputs $DATA/feature_space_adv.pt \
        --feature_noise_sigma 0.1 --evaluate_feature_noise_only \
        --output_path $OUT/appendix_l --device $DEVICE
fi
