#!/bin/bash
# GPU side of round 1: flywheel / label / world-action GNR variants, verifiers, closed-loop model on seed + round-1 data.
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAP="/home/sy3535/.local/bin/capped -m 32G"
O=runs/gnr/fly
D=$O/seed_states.npz,$O/r1_train.npz
while [ ! -f $O/r1_train.json ]; do sleep 30; done
tr() { local out=$1; shift; [ -f $out/DONE ] || { $CAP $PY scripts/gnr/train_gnr.py --out $out "$@" > $out.log 2>&1 && touch $out/DONE; }; }
mkdir -p $O/r1_all $O/r1_cap8 $O/cfg_r1 $O/wam_seed $O/wam_r1
tr $O/r1_all --data $D --steps 8000 --save_at 4000,8000 &
tr $O/r1_cap8 --data $D --per_scene_cap 8 --steps 8000 --save_at 4000,8000 &
wait
tr $O/cfg_r1 --data $D --label 1 --steps 8000 --save_at 4000,8000 &
tr $O/wam_seed --data $O/seed_states.npz --world 1 --steps 5000 --save_at 5000 &
wait
tr $O/wam_r1 --data $D --world 1 --steps 8000 --save_at 4000,8000 &
for h in cls wm both; do
  [ -f runs/gnr/ver/v0_$h/eval.json ] || $CAP $PY scripts/gnr/verifier.py --head $h --train $O/r1_train.npz \
      --eval $O/v0_val64.npz --out runs/gnr/ver/v0_$h > runs/gnr/ver_v0_$h.log 2>&1
done
wait
mkdir -p runs/gnr/cl
[ -f runs/gnr/cl/r1_h16_full/ema_20000.pt ] || $CAP $PY scripts/gnr/closed_loop.py train --data $D --state full \
    --out runs/gnr/cl/r1_h16_full > runs/gnr/cl/r1_h16_full.log 2>&1
touch $O/DONE_fly2_train
