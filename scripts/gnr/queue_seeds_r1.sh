#!/bin/bash
# Training seeds 1 and 2 of the round-1 configs (same flywheel data), for the 3-seed test evaluation.
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAP="/home/sy3535/.local/bin/capped -m 32G"
O=runs/gnr/fly
D=$O/seed_states.npz,$O/r1_train.npz
tr() { local out=$1; shift; mkdir -p $out; [ -f $out/DONE ] || { $CAP $PY scripts/gnr/train_gnr.py --out $out "$@" > $out.log 2>&1 && touch $out/DONE; }; }
for s in 1 2; do
  tr $O/r1_cap8_s$s --data $D --per_scene_cap 8 --steps 8000 --save_at 8000 --seed $s &
  tr $O/cfg_r1_s$s --data $D --label 1 --steps 4000 --save_at 4000 --seed $s &
  wait
done
for s in 1 2; do
  [ -f runs/gnr/cl/r1_h16_full_s$s/ema_20000.pt ] || $CAP $PY scripts/gnr/closed_loop.py train --data $D --state full \
      --seed $s --out runs/gnr/cl/r1_h16_full_s$s > runs/gnr/cl/r1_h16_full_s$s.log 2>&1 &
done
wait
touch $O/DONE_seeds_r1
