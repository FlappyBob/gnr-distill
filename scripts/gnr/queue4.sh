#!/bin/bash
# After queue3: two more training seeds of the residual GNR (5k steps = the val-best length of seed 0), val/test pass@64.
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAP=/home/sy3535/.local/bin/capped
O=runs/gnr
while [ ! -f $O/DONE3 ]; do sleep 30; done
for s in 1 2; do
  [ -f $O/v0_s$s/ema_5000.pt ] || $CAP -m 32G $PY scripts/gnr/train_gnr.py --out $O/v0_s$s --seed $s --steps 5000 --save_at 5000 > $O/v0_s$s.log 2>&1
  for sp in val test; do
    [ -f $O/v0_s$s/${sp}_5000/summary.json ] || $CAP -m 120G $PY scripts/gnr/eval_gnr.py --workers 16 --method gnr \
      --ckpt $O/v0_s$s/ema_5000.pt --split $sp --seed $s --out $O/v0_s$s/${sp}_5000 2>&1 | grep '^{' >> $O/evals.log
  done
done
touch $O/DONE4
