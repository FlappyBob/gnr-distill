#!/bin/bash
# GNR follow-ups, data: seed replays with states, v0 proposals on train scenes (flywheel round 1 / verifier data),
# v0 proposals on val and test (verifier evaluation). One SimPool job at a time, 16 workers under a 120 GB cap.
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAP="/home/sy3535/.local/bin/capped -m 120G"
O=runs/gnr/fly
mkdir -p $O
[ -f $O/seed_states.npz ] || $CAP $PY scripts/gnr/collect.py --method seed --splits train,train_aug --states 1 --out $O/seed_states.npz >> $O/collect.log 2>&1
[ -f $O/v0_val64.npz ] || $CAP $PY scripts/gnr/collect.py --ckpt runs/gnr/v0/ema_5000.pt --splits val --S 64 --out $O/v0_val64.npz >> $O/collect.log 2>&1
[ -f $O/r1_train.npz ] || $CAP $PY scripts/gnr/collect.py --ckpt runs/gnr/v0/ema_5000.pt --splits train,train_aug --S 16 --states 1 --seed 1 --out $O/r1_train.npz >> $O/collect.log 2>&1
[ -f $O/v0_test64.npz ] || $CAP $PY scripts/gnr/collect.py --ckpt runs/gnr/v0/ema_5000.pt --splits test --S 64 --out $O/v0_test64.npz >> $O/collect.log 2>&1
touch $O/DONE_fly1
