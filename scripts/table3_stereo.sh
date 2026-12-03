#!/bin/bash
# Table 3: stereo matching (PSMNet on KITTI 2015). Runs from stereo/ (see stereo/README.md for setup).
cd "$(dirname "$0")/../stereo"
bash bash/run_perturb_fgsm_psmnet.sh
bash bash/run_perturb_ifgsm_psmnet.sh
bash bash/run_defense_psmnet.sh
