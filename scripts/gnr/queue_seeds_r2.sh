#!/bin/bash
# Training seeds 1 and 2 of the chosen flywheel model (round 2, cap 8, 4k steps; same data as seed 0).
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAP="/home/sy3535/.local/bin/capped -m 32G"
O=runs/gnr/fly
D=$O/seed_states.npz,$O/r1_train.npz,$O/r2_train.npz
while [ ! -f $O/DONE_seeds_r1 ]; do sleep 30; done
for s in 1 2; do
  mkdir -p $O/r2_s$s
  [ -f $O/r2_s$s/DONE ] || { $CAP $PY scripts/gnr/train_gnr.py --out $O/r2_s$s --data $D --per_scene_cap 8 --steps 4000 \
      --save_at 4000 --seed $s > $O/r2_s$s.log 2>&1 && touch $O/r2_s$s/DONE; } &
done
wait
touch $O/DONE_seeds_r2
