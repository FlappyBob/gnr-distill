#!/bin/bash
# Sim side of round 1 (one SimPool job at a time, 120 GB cap): val pass@S of every round-1 checkpoint as it appears.
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAP="/home/sy3535/.local/bin/capped -m 120G"
O=runs/gnr/fly
LOG=$O/evals.log
while [ ! -f $O/DONE_fly1 ]; do sleep 30; done
wt() { while [ ! -f $1 ]; do sleep 30; done; sleep 5; }
ev() { local ck=$1 out=$2; shift 2; wt $ck; [ -f $out.json ] || $CAP $PY scripts/gnr/collect.py --ckpt $ck --splits val \
    --S 64 --out $out.npz "$@" 2>&1 | grep '^{' >> $LOG; }
cl() { local ck=$1 out=$2; shift 2; wt $ck; [ -f $out.json ] || $CAP $PY scripts/gnr/closed_loop.py eval --ckpt $ck \
    --split val --out $out "$@" 2>&1 | grep '^{' >> $LOG; }
for st in full cmd; do
  cl runs/gnr/cl/seed_h16_$st/ema_20000.pt runs/gnr/cl/seed_h16_$st/val_S16 --S 16
  cl runs/gnr/cl/seed_h16_$st/ema_20000.pt runs/gnr/cl/seed_h16_$st/val_zero --S 1 --zero_noise 1
done
for r in r1_all r1_cap8; do for s in 4000 8000; do ev $O/$r/ema_$s.pt $O/$r/val64_$s; done; done
for s in 4000 8000; do for w in 1 2 3; do ev $O/cfg_r1/ema_$s.pt $O/cfg_r1/val64_${s}_w$w --w $w; done; done
ev $O/wam_seed/ema_5000.pt $O/wam_seed/val64_5000
for s in 4000 8000; do ev $O/wam_r1/ema_$s.pt $O/wam_r1/val64_$s; done
cl runs/gnr/cl/r1_h16_full/ema_20000.pt runs/gnr/cl/r1_h16_full/val_S16 --S 16
cl runs/gnr/cl/r1_h16_full/ema_10000.pt runs/gnr/cl/r1_h16_full/val10k_S16 --S 16
touch $O/DONE_fly2_eval
