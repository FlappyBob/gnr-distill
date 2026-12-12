#!/usr/bin/env bash
# Route A predicting 10 keypoints (wrist, 5 tips, thumb MCP, 3 knuckles) instead of 6; same recipe as runs/routeA/s*.
cd /local_data/sy3535/code/SparrowWAM
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl SPARROW_FINGER_SCALE=1.1
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
for s in 0 1 2; do
  ( $PY scripts/baselines/train_route.py --route A --n_kp 10 --steps 15000 --seed $s --skip_test --out runs/A10/s$s > logs/A10_s$s.log 2>&1
    $PY scripts/sim/policy_eval.py --run runs/A10/s$s --split test --out runs/A10/s$s/eval --exec_k 4 --repeats 1 --videos 0 --workers 40 > logs/A10_eval_s$s.log 2>&1 ) &
done
wait
echo ALL_DONE
