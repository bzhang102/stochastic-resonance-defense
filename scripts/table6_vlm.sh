#!/bin/bash
# Table 6: CLIP ViT-L/14-336 image-text alignment on COCO-Caption, without and with AT;
# The PGD budget is measured on the normalized CLIP input (--attack_space normalized).
# zero-shot ImageNet with CLIP ViT-B/32 (SR alone; see vlm/run_zeroshot_imagenet.py for TTC / CSR).
source "$(dirname "$0")/common.sh"
python vlm/run_coco_alignment.py --sr_levels 1 2 3 --attack_space normalized --output_path $OUT/table6/no_defense --device $DEVICE
[ -f $CKPT/clip_at/vision.pth ] || python vlm/train_clip_at.py --output_path $CKPT/clip_at/vision.pth --device $DEVICE
python vlm/run_coco_alignment.py --vision_checkpoint $CKPT/clip_at/vision.pth --sr_levels 1 2 3 --attack_space normalized \
    --output_path $OUT/table6/at --device $DEVICE
python vlm/run_zeroshot_imagenet.py --imagenet_val $IMAGENET_VAL --sr_levels 3 \
    --output_path $OUT/zeroshot_imagenet --device $DEVICE
