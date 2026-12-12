#!/bin/bash
# One flywheel round: sample S=16 per training scene from the previous round's model, keep the simulator-verified
# successes, retrain GNR from scratch on (all earlier data + these), evaluate val pass@64.
#   fly_round.sh NAME PREV_CKPT "DATA_FILES(comma)" [extra train_gnr args...]
# e.g. fly_round.sh r2 runs/gnr/fly/r1_cap8/ema_8000.pt runs/gnr/fly/seed_states.npz,runs/gnr/fly/r1_train.npz --per_scene_cap 8
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAPS="/home/sy3535/.local/bin/capped -m 120G"
CAPT="/home/sy3535/.local/bin/capped -m 32G"
O=runs/gnr/fly
N=$1 PREV=$2 DATA=$3; shift 3
SEED=${SEED:-0}
[ -f $O/${N}_train.json ] || $CAPS $PY scripts/gnr/collect.py --ckpt $PREV --splits train,train_aug --S 16 --states 1 \
    --seed $((SEED * 100 + ${N#r})) --out $O/${N}_train.npz >> $O/collect.log 2>&1
mkdir -p $O/$N
[ -f $O/$N/DONE ] || { $CAPT $PY scripts/gnr/train_gnr.py --out $O/$N --data $DATA,$O/${N}_train.npz --steps 8000 \
    --save_at 4000,8000 --seed $SEED "$@" > $O/$N.log 2>&1 && touch $O/$N/DONE; }
for s in 4000 8000; do
  [ -f $O/$N/val64_$s.json ] || $CAPS $PY scripts/gnr/collect.py --ckpt $O/$N/ema_$s.pt --splits val --S 64 \
      --out $O/$N/val64_$s.npz 2>&1 | grep '^{' >> $O/evals.log
done
touch $O/$N/ROUND_DONE
