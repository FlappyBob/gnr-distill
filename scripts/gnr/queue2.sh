#!/bin/bash
# GNR probe, second half (replaces queue.sh after its shell was stopped on 2026-11-04): every job runs through
# ~/.local/bin/capped (exp.slice, shared 300 GB budget), one simulator-pool job at a time.
#   bash scripts/gnr/queue2.sh <pid of a still-running eval to wait for, or 0>
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAP=/home/sy3535/.local/bin/capped
G=scripts/gnr
O=runs/gnr
ev() {  # out args...
  [ -f $O/$1/summary.json ] || $CAP -m 120G $PY $G/eval_gnr.py --workers 16 --out $O/$1 "${@:2}" 2>&1 | grep '^{' >> $O/evals.log
}
[ "$1" != "0" ] && while kill -0 $1 2>/dev/null; do sleep 15; done
for s in val test; do
  ev base/replay_$s --method replay --split $s
  ev base/nn_$s --method nn --split $s
  ev base/noise_$s --method noise --split $s
done
while [ ! -f $O/v0/ema_20000.pt ] || [ ! -f $O/abs/ema_20000.pt ]; do sleep 30; done
for r in v0 abs; do for k in 5000 10000 20000; do for s in val test; do
  ev $r/${s}_$k --method gnr --ckpt $O/$r/ema_$k.pt --split $s
done; done; done
[ -f $O/n50/ema_20000.pt ] || $CAP -m 32G $PY $G/train_gnr.py --out $O/n50 --max_scenes 50 > $O/n50.log 2>&1
for k in 5000 10000 20000; do for s in val test; do
  ev n50/${s}_$k --method gnr --ckpt $O/n50/ema_$k.pt --split $s
done; done
touch $O/DONE
