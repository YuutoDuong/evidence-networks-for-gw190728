#!/bin/bash
# Train every network: seeds 0-2 of each cloud prior (agnostic, superradiance) and network (HL, HLV).
# Waits until 06 has finished the vacuum and that prior's simulations (main set: 6 blocks of 50,000;
# loud set: 2 blocks), skips networks already saved, and logs each training to
# logs/07_<prior>_<network>_s<seed>.log.  An optional list of priors after the epochs limits the run;
# GWNET_BOX=injections in the environment trains the twin networks of the injections' box (sim.py).
#
# From the repository root:  bash scripts/train_all.sh [epochs] [priors...]
#   e.g.  GWNET_BOX=injections bash scripts/train_all.sh 60 agnostic
cd "$(dirname "$0")" || exit 1
PY=${PYTHON:-python}
EPOCHS=${1:-60}
shift
CLOUDS=${*:-agnostic superradiance}
SUF=${GWNET_BOX:+_$GWNET_BOX}
MODELS=../models${GWNET_BOX:+/$GWNET_BOX}
MAIN_BLOCKS=6
LOUD_BLOCKS=2
blocks() { ls ../data/"$1$SUF"/"$2"_params_*.npz 2>/dev/null | wc -l; }
ready() { [ "$(blocks simulations "$1")" -eq $MAIN_BLOCKS ] && [ "$(blocks simulations_loud "$1")" -eq $LOUD_BLOCKS ]; }
for cloud in $CLOUDS; do
  until ready vacuum && ready $cloud; do sleep 60; done
  for network in HL HLV; do
    for seed in 0 1 2; do
      [ -f "$MODELS/${cloud}_${network}_s${seed}.pt" ] && continue
      nice -n 5 $PY 07_train.py "$cloud" "$network" "$seed" "$EPOCHS" > "../logs/07${SUF}_${cloud}_${network}_s${seed}.log" 2>&1
    done
  done
done
echo "ALL TRAINED"
