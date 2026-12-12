#!/bin/bash
# Final test evaluation (100 test scenes), run once after every choice was made on val. 3 training seeds per method
# (seed 0 = the val-selected run, seeds 1-2 = same data and settings, other initialisation / batches / subsampling).
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAPS="/home/sy3535/.local/bin/capped -m 120G"
O=runs/gnr/test
mkdir -p $O
LOG=$O/evals.log
for f in runs/gnr/ver/DONE_wmver runs/gnr/fly/DONE_seeds_r2; do while [ ! -f $f ]; do sleep 30; done; done
wt() { while [ ! -f $1 ]; do sleep 30; done; sleep 5; }
ev() { local ck=$1 out=$2; shift 2; wt $ck
  [ -f $out.json ] || $CAPS $PY scripts/gnr/collect.py --ckpt $ck --splits test --out $out.npz "$@" 2>&1 | grep '^{' >> $LOG; }
cl() { local ck=$1 out=$2; shift 2; wt $ck
  [ -f $out.json ] || $CAPS $PY scripts/gnr/closed_loop.py eval --ckpt $ck --split test --out $out "$@" 2>&1 | grep '^{' >> $LOG; }
F=runs/gnr/fly; C=runs/gnr/cl
for i in 0 1 2; do
  sfx=$([ $i = 0 ] && echo "" || echo "_s$i")
  v0=$([ $i = 0 ] && echo runs/gnr/v0 || echo runs/gnr/v0_s$i)
  ev $F/r2$sfx/ema_4000.pt $O/fly_s$i --S 64 --seed $i
  ev $F/r2$sfx/ema_4000.pt $O/fly_zero_s$i --S 1 --noise_kind zero
  ev $v0/ema_5000.pt $O/v0_zero_s$i --S 1 --noise_kind zero
  ev $v0/ema_5000.pt $O/v0_T0.5_s$i --S 64 --temp 0.5 --seed $i
  ev $F/cfg_r1$sfx/ema_4000.pt $O/cfg_s$i --S 64 --seed $i
  ev $F/r1_cap8$sfx/ema_8000.pt $O/r1_s$i --S 64 --seed $i
  cl $C/clfly1$sfx/ema_20000.pt $O/clfly_s$i --S 16 --seed $i
  cl $C/clfly1$sfx/ema_20000.pt $O/clfly_zero_s$i --S 1 --zero_noise 1
  cl $C/r1_h16_full$sfx/ema_20000.pt $O/cl_s$i --S 16 --seed $i
  cl $C/r1_h16_full$sfx/ema_20000.pt $O/cl_wm4_s$i --S 16 --seed $i --wm runs/E_sm/v3/best.pt --n_cand 4
done
touch $O/DONE
