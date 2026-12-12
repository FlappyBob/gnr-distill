#!/usr/bin/env bash
# Data-side improvement for every route: fine-tune on DexYCB + simulator-verified human demos
# (a) successful GT replays, (b) augmented replays (K=48, cap 4 per scene). 300-episode test evals.
cd /local_data/sy3535/code/SparrowWAM
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
run() { $PY scripts/sim/finetune_verified.py --workers 64 "$@" ; }
run --route D --init runs/night/D_lam01_s0 --source runs/aug/v1_K48/seqs.pkl --max_per_scene 4 --steps 2 --out runs/verified/D_s0_aug48_cap4 > logs/v_D_aug48.log 2>&1
run --route B --init runs/routeB_long/s0 --source replay --steps 2 --out runs/verified/B_s0_replay > logs/v_B_replay.log 2>&1
run --route B --init runs/routeB_long/s0 --source runs/aug/v1_K48/seqs.pkl --max_per_scene 4 --steps 2 --out runs/verified/B_s0_aug48_cap4 > logs/v_B_aug48.log 2>&1
run --route C --init runs/routeC/world01_s0 --source replay --exec_k 8 --repeats 1 --out runs/verified/C_s0_replay > logs/v_C_replay.log 2>&1
run --route C --init runs/routeC/world01_s0 --source runs/aug/v1_K48/seqs.pkl --max_per_scene 4 --exec_k 8 --repeats 1 --out runs/verified/C_s0_aug48_cap4 > logs/v_C_aug48.log 2>&1
run --route A --init runs/routeA/s0 --source replay --repeats 1 --out runs/verified/A_s0_replay > logs/v_A_replay.log 2>&1
run --route A --init runs/routeA/s0 --source runs/aug/v1_K48/seqs.pkl --max_per_scene 4 --repeats 1 --out runs/verified/A_s0_aug48_cap4 > logs/v_A_aug48.log 2>&1
echo ALL_DONE
