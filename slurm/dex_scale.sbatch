#!/bin/bash
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%A_%a.out
# DexYCB test-time scaling + MPC baseline on the same held-out scenes (2026-12-03), STEP selects:
#   smoke   GNR eval on 4 test scenes x 4 samples + MPC (16 x 2) on 2 test scenes; exit 1 unless both write results
#   scale   array 0-1: DexYCB GNR (out/fly/r1/final.pt) on test (100 scenes) / val (51) with S = 256 samples
#   mpc     array 0-11: DIAL-MPC 64 x 8 on all test scenes, nominal friction, seed i%3, shard i/3 of 4
#   report  pass@k curve for k = 1..256 and MPC solve rate (per seed, any of 3) -> out/dexscale/report.{json,md}
set -e
export MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu GNR_DATA=dexycb
PY=/scratch/sy3535/envs/sparrowwam/bin/python
T=scripts/gnr/taco/taco.py
CK=out/fly/r1/final.pt
O=out/dexscale
cd /scratch/sy3535/code/GNR
mkdir -p $O
echo "start $(date) host $(hostname) step $STEP task ${SLURM_ARRAY_TASK_ID:-}"
case $STEP in
smoke)
    rm -rf $O/smoke
    $PY -u $T eval --ckpt $CK --split test --S 4 --max_scenes 4 --out $O/smoke/eval
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_THREADS=1 $PY -u scripts/gnr/mpc_dial.py --setting nominal --split test \
        --n_scenes 2 --opt_seed 0 --n 16 --iters 2 --workers 8 --slots 8 --max_models 4 --out $O/smoke/mpc
    [ -f $O/smoke/eval.json ] && [ -f $O/smoke/mpc/result.npz ] || { echo "SMOKE FAIL"; exit 1; }
    $PY -u scripts/gnr/dex_scale_report.py --root $O --smoke
    echo SMOKE PASS ;;
scale)
    SPL=(test val); s=${SPL[$SLURM_ARRAY_TASK_ID]}
    $PY -u $T eval --ckpt $CK --split $s --S 256 --workers 22 --slots 32 --out $O/${s}_S256 ;;
mpc)
    i=$SLURM_ARRAY_TASK_ID; SEED=$((i % 3)); SHARD=$((i / 3))
    OUT=$O/mpc_test_s$SEED/shard$SHARD
    if [ -f $OUT/result.npz ]; then echo "exists"; exit 0; fi
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_THREADS=1 $PY -u scripts/gnr/mpc_dial.py --setting nominal --split test \
        --n_scenes 0 --opt_seed $SEED --shard $SHARD --n_shards 4 --n 64 --iters 8 --workers 16 --slots 32 \
        --max_models 4 --out $OUT ;;
report)
    $PY -u scripts/gnr/dex_scale_report.py --root $O ;;
esac
echo "end $(date)"
