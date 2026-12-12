#!/bin/bash
# Verifiers v2: held-out early stopping, weight decay, optional within-scene ranking loss; val ranking of v0 proposals.
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAP="/home/sy3535/.local/bin/capped -m 32G"
O=runs/gnr/fly
v() { local n=$1; shift; [ -f runs/gnr/ver/$n/eval.json ] || $CAP $PY scripts/gnr/verifier.py --train $O/r1_train.npz \
    --eval $O/v0_val64.npz --out runs/gnr/ver/$n --steps 6000 --wd 0.05 "$@" > runs/gnr/ver_$n.log 2>&1; }
v v2_wm --head wm &
v v2_cls_rank --head cls --rank 1 &
wait
v v2_both_rank --head both --rank 1 &
v v2_cls --head cls &
wait
