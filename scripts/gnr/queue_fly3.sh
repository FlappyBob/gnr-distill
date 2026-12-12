#!/bin/bash
# After the round-1 evals: zero-latent open-loop baselines, flywheel round 2 from the val-best round-1 model,
# closed-loop flywheel round 1 (the chunk model's own closed-loop successes on training scenes).
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAPS="/home/sy3535/.local/bin/capped -m 120G"
CAPT="/home/sy3535/.local/bin/capped -m 32G"
O=runs/gnr/fly
while [ ! -f $O/DONE_fly2_eval ]; do sleep 30; done
for sp in val test; do
  [ -f $O/v0_${sp}_zero.json ] || $CAPS $PY scripts/gnr/collect.py --ckpt runs/gnr/v0/ema_5000.pt --splits $sp --S 1 \
      --noise_kind zero --out $O/v0_${sp}_zero.npz 2>&1 | grep '^{' >> $O/evals.log
done
BEST=$($PY - <<'PY'
import json
best = None
for r in ('r1_all', 'r1_cap8'):
    for s in (4000, 8000):
        p = json.load(open(f'runs/gnr/fly/{r}/val64_{s}.json'))['val_pass']
        key = (round(p['1'], 4), round(p['16'], 4))
        if best is None or key > best[0]:
            best = (key, r, s)
print(best[1], best[2])
PY
)
set -- $BEST; R1=$1; ST=$2
echo "round-2 base: $R1 ema_$ST" >> $O/evals.log
CAPARG=""; [ "$R1" = r1_cap8 ] && CAPARG="--per_scene_cap 8"
scripts/gnr/fly_round.sh r2 $O/$R1/ema_$ST.pt $O/seed_states.npz,$O/r1_train.npz $CAPARG
# closed-loop flywheel: rollouts of the closed-loop chunk model (seed + r1 data) on the training scenes
CL=runs/gnr/cl/r1_h16_full/ema_20000.pt
[ -f runs/gnr/cl/r1_h16_full/train_S8.json ] || $CAPS $PY scripts/gnr/closed_loop.py eval --ckpt $CL --split train,train_aug \
    --S 8 --states 1 --seed 7 --out runs/gnr/cl/r1_h16_full/train_S8 2>&1 | grep '^{' >> $O/evals.log
[ -f runs/gnr/cl/clfly1/ema_20000.pt ] || $CAPT $PY scripts/gnr/closed_loop.py train --state full --per_scene_cap 8 \
    --data $O/seed_states.npz,$O/r1_train.npz,runs/gnr/cl/r1_h16_full/train_S8.npz --out runs/gnr/cl/clfly1 \
    > runs/gnr/cl/clfly1.log 2>&1
for n in val_S16:--S\ 16 val_zero:--S\ 1\ --zero_noise\ 1; do
  o=${n%%:*}; args=${n#*:}
  [ -f runs/gnr/cl/clfly1/$o.json ] || $CAPS $PY scripts/gnr/closed_loop.py eval --ckpt runs/gnr/cl/clfly1/ema_20000.pt \
      --split val --out runs/gnr/cl/clfly1/$o $args 2>&1 | grep '^{' >> $O/evals.log
done
touch $O/DONE_fly3
