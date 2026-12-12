#!/usr/bin/env bash
# Main flywheel comparison: 4 routes, seed-0 checkpoints, 3 rounds, 4 rollouts per train scene per round.
cd /local_data/sy3535/code/SparrowWAM
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
$PY scripts/sim/flywheel.py --route D --init runs/night/D_lam01_s0 --out runs/fly/D_s0 --rounds 3 --samples 4 --steps 2 --exec_k 4 --workers 32 > logs/fly_D_s0.log 2>&1 &
$PY scripts/sim/flywheel.py --route B --init runs/routeB_long/s0 --out runs/fly/B_s0 --rounds 3 --samples 4 --steps 2 --exec_k 4 --workers 32 > logs/fly_B_s0.log 2>&1 &
wait
$PY scripts/sim/flywheel.py --route C --init runs/routeC/world01_s0 --out runs/fly/C_s0 --rounds 3 --samples 4 --explore 0.01 --exec_k 8 --workers 32 > logs/fly_C_s0.log 2>&1 &
$PY scripts/sim/flywheel.py --route A --init runs/routeA/s0 --out runs/fly/A_s0 --rounds 3 --samples 4 --explore 0.01 --exec_k 4 --workers 32 > logs/fly_A_s0.log 2>&1 &
wait
echo ALL_DONE
