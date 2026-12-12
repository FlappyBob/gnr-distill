#!/usr/bin/env bash
# Flywheel for model seeds 1 and 2 of every route (same settings as the seed-0 main run). Waits for the main run.
cd /local_data/sy3535/code/SparrowWAM
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
until grep -q ALL_DONE logs/fly_main.log; do sleep 60; done
for s in 1 2; do
  $PY scripts/sim/flywheel.py --route D --init runs/night/D_lam01_s$s --out runs/fly/D_s$s --rounds 3 --samples 4 --steps 2 --exec_k 4 --workers 48 > logs/fly_D_s$s.log 2>&1 &
  $PY scripts/sim/flywheel.py --route B --init runs/routeB_long/s$s --out runs/fly/B_s$s --rounds 3 --samples 4 --steps 2 --exec_k 4 --workers 48 > logs/fly_B_s$s.log 2>&1 &
  $PY scripts/sim/flywheel.py --route C --init runs/routeC/world01_s$s --out runs/fly/C_s$s --rounds 3 --samples 4 --explore 0.01 --exec_k 8 --workers 48 > logs/fly_C_s$s.log 2>&1 &
  $PY scripts/sim/flywheel.py --route A --init runs/routeA/s$s --out runs/fly/A_s$s --rounds 3 --samples 4 --explore 0.01 --exec_k 4 --workers 48 > logs/fly_A_s$s.log 2>&1 &
  wait
done
echo ALL_DONE
