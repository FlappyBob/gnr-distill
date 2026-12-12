#!/bin/bash
# GNR probe after the PPO seed rollouts: two trainings (residual v0, absolute abs) in parallel while the baselines
# run on the simulator pool (16 workers, max_models 8, 120 GB cap), then val/test pass@S of every saved checkpoint, then a 50-scene seed-data ablation.
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
G=scripts/gnr
O=runs/gnr
ev() {  # out args...
  [ -f $O/$1/summary.json ] || systemd-run --user --scope -q -p MemoryMax=120G -p MemorySwapMax=0 \
    $PY $G/eval_gnr.py --workers 16 --out $O/$1 "${@:2}" 2>&1 | grep '^{' >> $O/evals.log
}
[ -f $O/v0/ema_20000.pt ] || $PY $G/train_gnr.py --out $O/v0 > $O/v0.log 2>&1 &
[ -f $O/abs/ema_20000.pt ] || $PY $G/train_gnr.py --out $O/abs --absolute 1 > $O/abs.log 2>&1 &
for s in val test; do
  ev base/replay_$s --method replay --split $s
  ev base/nn_$s --method nn --split $s
  ev base/noise_$s --method noise --split $s
done
wait
for r in v0 abs; do for k in 5000 10000 20000; do for s in val test; do
  ev $r/${s}_$k --method gnr --ckpt $O/$r/ema_$k.pt --split $s
done; done; done
[ -f $O/n50/ema_20000.pt ] || $PY $G/train_gnr.py --out $O/n50 --max_scenes 50 > $O/n50.log 2>&1
for k in 5000 10000 20000; do for s in val test; do
  ev n50/${s}_$k --method gnr --ckpt $O/n50/ema_$k.pt --split $s
done; done
touch $O/DONE
