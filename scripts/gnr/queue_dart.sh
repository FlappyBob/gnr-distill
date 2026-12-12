#!/bin/bash
# After the test queue: flywheel under actuation noise (k = 0.2, DART-style), closed loop vs open loop, val only.
#  closed loop: the closed-loop flywheel model's own successful rollouts under noise (states + its noise-free commands)
#  open loop:   the round-2 model's open-loop plans that succeeded under noise
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAPS="/home/sy3535/.local/bin/capped -m 120G"
CAPT="/home/sy3535/.local/bin/capped -m 32G"
F=runs/gnr/fly; C=runs/gnr/cl; O=runs/gnr/rob
LOG=$O/evals.log
while [ ! -f runs/gnr/test/DONE ]; do sleep 30; done
[ -f $C/clfly1/train_S8_k0.2.json ] || $CAPS $PY scripts/gnr/closed_loop.py eval --ckpt $C/clfly1/ema_20000.pt --split train,train_aug \
    --S 8 --states 1 --seed 11 --act_noise 0.2 --out $C/clfly1/train_S8_k0.2 2>&1 | grep '^{' >> $LOG
[ -f $C/cldart/ema_20000.pt ] || setsid $CAPT $PY scripts/gnr/closed_loop.py train --state full --per_scene_cap 8 \
    --data $F/seed_states.npz,$F/r1_train.npz,$C/r1_h16_full/train_S8.npz,$C/clfly1/train_S8_k0.2.npz --out $C/cldart > $C/cldart.log 2>&1 &
[ -f $F/r3n_train.json ] || $CAPS $PY scripts/gnr/collect.py --ckpt $F/r2/ema_4000.pt --splits train,train_aug --S 16 --seed 13 \
    --act_noise 0.2 --out $F/r3n_train.npz 2>&1 | grep '^{' >> $LOG
mkdir -p $F/r3n
[ -f $F/r3n/DONE ] || { $CAPT $PY scripts/gnr/train_gnr.py --out $F/r3n --data $F/seed_states.npz,$F/r1_train.npz,$F/r2_train.npz,$F/r3n_train.npz \
    --per_scene_cap 8 --steps 4000 --save_at 4000 > $F/r3n.log 2>&1 && touch $F/r3n/DONE; }
wait
while [ ! -f $C/cldart/ema_20000.pt ]; do sleep 30; done
for k in 0.2 0; do
  [ -f $O/cldart_k$k.json ] || $CAPS $PY scripts/gnr/closed_loop.py eval --ckpt $C/cldart/ema_20000.pt --split val --S 16 \
      --act_noise $k --out $O/cldart_k$k 2>&1 | grep '^{' >> $LOG
  [ -f $O/r3n_k$k.json ] || $CAPS $PY scripts/gnr/collect.py --ckpt $F/r3n/ema_4000.pt --splits val --S 16 \
      --act_noise $k --out $O/r3n_k$k.npz 2>&1 | grep '^{' >> $LOG
done
touch $O/DONE_dart
