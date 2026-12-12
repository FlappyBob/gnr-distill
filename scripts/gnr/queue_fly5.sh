#!/bin/bash
# Robustness to actuation noise (val): open-loop GNR (v0, flywheel r2) vs closed-loop GNR vs PPO tracker, plus the
# zero-latent open-loop flywheel baseline. One SimPool job at a time.
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAPS="/home/sy3535/.local/bin/capped -m 120G"
O=runs/gnr/rob
mkdir -p $O
LOG=$O/evals.log
while [ ! -f runs/gnr/fly/DONE_fly4 ]; do sleep 30; done
[ -f runs/gnr/fly/r2/val_zero_4000.json ] || $CAPS $PY scripts/gnr/collect.py --ckpt runs/gnr/fly/r2/ema_4000.pt --splits val \
    --S 1 --noise_kind zero --out runs/gnr/fly/r2/val_zero_4000.npz 2>&1 | grep '^{' >> runs/gnr/fly/evals.log
for k in 0.2 0.5; do
  [ -f $O/ppo_k$k.json ] || $CAPS $PY scripts/gnr/collect.py --method ppo --splits val --S 16 --act_noise $k --out $O/ppo_k$k.npz 2>&1 | grep '^{' >> $LOG
  [ -f $O/v0_k$k.json ] || $CAPS $PY scripts/gnr/collect.py --ckpt runs/gnr/v0/ema_5000.pt --splits val --S 16 --act_noise $k --out $O/v0_k$k.npz 2>&1 | grep '^{' >> $LOG
  [ -f $O/r2_k$k.json ] || $CAPS $PY scripts/gnr/collect.py --ckpt runs/gnr/fly/r2/ema_4000.pt --splits val --S 16 --act_noise $k --out $O/r2_k$k.npz 2>&1 | grep '^{' >> $LOG
  for c in r1_h16_full clfly1; do
    [ -f $O/cl_${c}_k$k.json ] || $CAPS $PY scripts/gnr/closed_loop.py eval --ckpt runs/gnr/cl/$c/ema_20000.pt --split val --S 16 \
        --act_noise $k --out $O/cl_${c}_k$k 2>&1 | grep '^{' >> $LOG
  done
done
[ -f $O/ppo_k0.json ] || $CAPS $PY scripts/gnr/collect.py --method ppo --splits val --S 1 --out $O/ppo_k0.npz 2>&1 | grep '^{' >> $LOG
touch $O/DONE
