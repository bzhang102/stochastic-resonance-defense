#!/bin/bash
# Figures 4-5: RAFT on DAVIS under PGD / FGSM, SR vs output-space ensemble; adverse weather.
source "$(dirname "$0")/common.sh"
python optical_flow/run_raft.py --davis_root $DAVIS --attacks pgd fgsm --sr_levels 1 2 3 \
    --output_ensemble --output_path $OUT/fig4 --device $DEVICE
# Weather: generate snow / rain first frames with Distracting Downpour (Schmalfuss et al.) into
# $DATA/DAVIS_snow and $DATA/DAVIS_rain (same layout as $DAVIS), then:
for WEATHER in snow rain; do
    if [ -d $DATA/DAVIS_$WEATHER ]; then
        python optical_flow/run_raft.py --davis_root $DAVIS --attacks none --perturbed_root $DATA/DAVIS_$WEATHER \
            --sr_levels 1 2 3 --output_path $OUT/flow_weather/$WEATHER --device $DEVICE
    fi
done
