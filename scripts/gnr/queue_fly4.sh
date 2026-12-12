#!/bin/bash
# After fly3: latent-temperature sweep (open loop), world-model lookahead in the closed loop, zero-shot full-episode
# world-model verifier. One SimPool job at a time.
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAPS="/home/sy3535/.local/bin/capped -m 120G"
O=runs/gnr/fly
LOG=$O/evals.log
WM=runs/E_sm/v3/best.pt
while [ ! -f $O/DONE_fly3 ]; do sleep 30; done
for T in 0.5 0.25 0.75; do
  [ -f $O/v0_val64_T$T.json ] || $CAPS $PY scripts/gnr/collect.py --ckpt runs/gnr/v0/ema_5000.pt --splits val --S 64 \
      --temp $T --out $O/v0_val64_T$T.npz 2>&1 | grep '^{' >> $LOG
done
for T in 0.5; do
  [ -f $O/r1_cap8/val64_8000_T$T.json ] || $CAPS $PY scripts/gnr/collect.py --ckpt $O/r1_cap8/ema_8000.pt --splits val \
      --S 64 --temp $T --out $O/r1_cap8/val64_8000_T$T.npz 2>&1 | grep '^{' >> $LOG
done
CL=runs/gnr/cl/r1_h16_full
for spec in "wm16:--n_cand 16" "wm4:--n_cand 4" "wm16l16:--n_cand 16 --look 16"; do
  o=${spec%%:*}; args=${spec#*:}
  [ -f $CL/val_S16_$o.json ] || $CAPS $PY scripts/gnr/closed_loop.py eval --ckpt $CL/ema_20000.pt --split val --S 16 \
      --wm $WM $args --out $CL/val_S16_$o 2>&1 | grep '^{' >> $LOG
done
[ -f $CL/val_zero.json ] || $CAPS $PY scripts/gnr/closed_loop.py eval --ckpt $CL/ema_20000.pt --split val --S 1 --zero_noise 1 \
    --out $CL/val_zero 2>&1 | grep '^{' >> $LOG
for sp in val test; do
  [ -f runs/gnr/ver/sm_wm_$sp.json ] || /home/sy3535/.local/bin/capped -m 24G $PY scripts/gnr/wm_verify.py --wm $WM \
      --eval $O/v0_${sp}64.npz --out runs/gnr/ver/sm_wm_$sp.json 2>&1 | grep '^{' >> $LOG
done
touch $O/DONE_fly4
