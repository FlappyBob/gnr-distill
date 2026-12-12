#!/usr/bin/env bash
# Generative-side variants of the route-D flywheel (seed-0 checkpoint, same budget as the main run).
cd /local_data/sy3535/code/SparrowWAM
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
$PY scripts/sim/flywheel.py --route D --init runs/night/D_lam01_s0 --out runs/fly/D_s0_cfg --rounds 3 --samples 4 --steps 2 --exec_k 4 --workers 64 --succ_cond 1 > logs/fly_D_s0_cfg.log 2>&1 &
$PY scripts/sim/flywheel.py --route D --init runs/night/D_lam01_s0 --out runs/fly/D_s0_seed --rounds 3 --samples 4 --steps 2 --exec_k 4 --workers 64 --seed_replay 1 > logs/fly_D_s0_seed.log 2>&1 &
wait
echo ALL_DONE
