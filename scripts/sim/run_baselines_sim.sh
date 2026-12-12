#!/usr/bin/env bash
# Closed-loop baseline grid: routes A-D x 3 model seeds x exec_k {4,8} x {val,test}, intent history.
cd /local_data/sy3535/code/SparrowWAM
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY=/local_data/sy3535/environment/sparrowwam/bin/python
for s in 0 1 2; do
  for k in 4 8; do
    for split in val test; do
      $PY -W ignore scripts/sim/policy_eval.py --split $split --history intent --exec_k $k --videos 0 --out runs/sim/base/A_s${s}_k${k}_$split --run runs/routeA/s$s > /dev/null 2>&1
      $PY -W ignore scripts/sim/policy_eval.py --split $split --history intent --exec_k $k --videos 0 --steps 2 --out runs/sim/base/B_s${s}_k${k}_$split --run runs/routeB_long/s$s > /dev/null 2>&1
      $PY -W ignore scripts/sim/policy_eval.py --split $split --history intent --exec_k $k --videos 0 --out runs/sim/base/C_s${s}_k${k}_$split --run runs/routeC/world01_s$s > /dev/null 2>&1
      $PY -W ignore scripts/sim/policy_eval.py --split $split --history intent --exec_k $k --videos 0 --steps 2 --out runs/sim/base/D_s${s}_k${k}_$split --run runs/night/D_lam01_s$s > /dev/null 2>&1
      echo "done s$s k$k $split $(date +%H:%M)"
    done
  done
done
echo ALL_DONE
