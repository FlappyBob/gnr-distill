#!/usr/bin/env bash
# Fine-tune every route on DexYCB + augmentation v2 (finger-opened controller, K=64), evaluated with finger scale 1.1.
cd /local_data/sy3535/code/SparrowWAM
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl SPARROW_FINGER_SCALE=1.1
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
S=runs/aug/v2_fs11_K64/seqs.pkl
run() { $PY scripts/sim/finetune_verified.py --workers 48 --source $S "$@" ; }
( run --route D --init runs/night/D_lam01_s0 --max_per_scene 4 --steps 2 --out runs/v2/D_cap4 > logs/v2_D_cap4.log 2>&1
  run --route B --init runs/routeB_long/s0 --max_per_scene 4 --steps 2 --out runs/v2/B_cap4 > logs/v2_B_cap4.log 2>&1
  run --route A --init runs/routeA/s0 --max_per_scene 4 --repeats 1 --out runs/v2/A_cap4 > logs/v2_A_cap4.log 2>&1 ) &
( run --route D --init runs/night/D_lam01_s0 --max_per_scene 8 --steps 2 --out runs/v2/D_cap8 > logs/v2_D_cap8.log 2>&1
  run --route C --init runs/routeC/world01_s0 --max_per_scene 4 --exec_k 8 --repeats 1 --out runs/v2/C_cap4 > logs/v2_C_cap4.log 2>&1
  run --route D --init runs/night/D_lam01_s1 --max_per_scene 4 --steps 2 --out runs/v2/D_s1_cap4 > logs/v2_D_s1_cap4.log 2>&1 ) &
wait
echo ALL_DONE
