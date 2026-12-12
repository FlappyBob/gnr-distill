#!/bin/bash
#SBATCH --job-name=gnr-taco-smoke
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# Gate of the GNR-on-TACO chain (2026-12-01, user-approved: "smoke 过了就交"). Builds the TACO references for our
# UR10e + Wuji (out/taco/refs_taco.npz etc.) and checks, exit 1 on any failure:
#  1. references: finite, horizon <= 101, each split >= 50 clips, test tools absent from train/val, every clip ends
#     >= 5 cm up, IK wrist error median <= 2 cm, >= 95% of the tool models settle within 2 cm on the table
#  2. MPC can retarget TACO at all: DIAL-MPC 64 x 3 iterations on 20 training scenes solves >= 3
#  3. plumbing: rows, 100 training steps (sigma 0.3), TACO val / gate eval, TACO model on DexYCB val, DexYCB model
#     (out/fly/r1/final.pt) on TACO test, report
set -e
export GNR_DATA=taco MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCH_THREADS=8
PY=/scratch/sy3535/envs/sparrowwam/bin/python
T=scripts/gnr/taco/taco.py
cd /scratch/sy3535/code/GNR
O=out/taco; S=$O/smoke
mkdir -p $O; rm -rf $S
echo "start $(date) host $(hostname)"
$PY -u $T build --workers 32
$PY -u $T settle --workers 16 --slots 4    # drop clips whose tool moves > 2 cm while settling; exit 1 if a split keeps < 60%
$PY -u $T check --out $O/check.json --workers 16 --slots 8
$PY -u scripts/gnr/mpc_dial.py --setting nominal --split train --n_scenes 20 --n 64 --iters 3 --save_succ 8 \
    --workers 16 --slots 32 --out $S/mpc/train_s0/shard0
$PY -u $T mpcgate --res $S/mpc/train_s0/shard0/result.npz --min 3
$PY -u $T rows --mpc $S/mpc --out $S/r0 --per_run 4
$PY -u scripts/gnr/train_gnr.py --data $S/r0/rows.npz --splits train --steps 100 --save_at 100 --src_sigma 0.3 \
    --out $S/r1
E="--S 2 --max_scenes 2 --workers 4 --slots 8"
$PY -u $T eval --ckpt $S/r1/ema_100.pt --split val $E --out $S/eval/x_val
$PY -u $T eval --ckpt $S/r1/ema_100.pt --split gate --tids $S/r0/gate.json $E --out $S/eval/x_gate
GNR_DATA=dexycb $PY -u $T eval --ckpt $S/r1/ema_100.pt --split val $E --out $S/eval/x_dexval
$PY -u $T eval --ckpt out/fly/r1/final.pt --split test $E --out $S/eval/dexref_test
$PY - <<'EOF'
import json
for k in ('x_val', 'x_gate', 'x_dexval', 'dexref_test'):
    d = json.load(open(f'out/taco/smoke/eval/{k}.json'))
    assert d['scenes'] == 2 and d['S'] == 2, (k, d)
    print(k, d['data'], 'pass1', d['pass1'], 'sample ms/traj', d['sample_ms_per_traj'])
EOF
echo "smoke ok $(date)"
