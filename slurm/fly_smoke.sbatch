#!/bin/bash
#SBATCH --job-name=gnr-fly-smoke
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# Gate for the overnight MPC -> GNR flywheel. Pass criterion (exit 1 otherwise):
#  1. mpc_dial shards: --n_scenes 0 --n_shards 175 --shard 3 runs exactly 2 scenes at friction x1.5 (saved in result)
#  2. pose copy 3 differs from copy 0 for every training scene
#  3. the whole flywheel plumbing runs on the existing 80-scene results: rows -> CPU training (200 steps) -> gate /
#     eval (2 scenes) -> next -> report
#  4. measures CPU training speed and writes out/fly/train_steps (8000 at most, fewer if slow, >= 2000)
set -e
export MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 TORCH_THREADS=8
PY=/scratch/sy3535/envs/sparrowwam/bin/python
cd /scratch/sy3535/code/GNR
O=out/fly_smoke; rm -rf $O out/mpc_smoke3; mkdir -p $O
echo "start $(date) host $(hostname)"
SPARROW_FRICTION_SCALE=1.5 $PY -u scripts/gnr/mpc_dial.py --setting fric15 --n_scenes 0 --n_shards 175 --shard 3 \
    --n 8 --iters 2 --workers 4 --slots 8 --out out/mpc_smoke3/fric15
$PY - <<'EOF'
import numpy as np, sys
sys.path.insert(0, 'scripts/gnr')
d = np.load('out/mpc_smoke3/fric15/result.npz')
assert len(d['scenes']) == 2 and abs(float(d['friction_scale']) - 1.5) < 1e-9, (d['scenes'], d['friction_scale'])
from mpc_dial import pick_scenes
R = dict(np.load('/scratch/sy3535/code/SparrowWAM/runs/E_data/refs_fs1.1_aug4.npz', allow_pickle=True))
s0, a0 = pick_scenes(R, 0, 0, 0); s3, a3 = pick_scenes(R, 0, 0, 3)
assert len(s0) == 350 and (a0 != a3).all() and (s0 == s3).all()
print('shard + fric15 + pose copies ok')
EOF
$PY -u scripts/gnr/mpc_fly.py rows --mpc out/mpc_small --out $O/r0
t0=$(date +%s)
$PY -u scripts/gnr/train_gnr.py --data $O/r0/rows.npz --steps 200 --save_at 200 --out $O/r1
t1=$(date +%s)
sps=$(python3 -c "print(($t1-$t0)/200)")
N=$(python3 -c "print(max(2000, min(8000, int(9000 / $sps) // 1000 * 1000)))")   # fit ~2.5 h per training job
mkdir -p out/fly; echo $N > out/fly/train_steps
echo "CPU training: $sps s/step (incl. setup) -> $N steps per round"
$PY -u scripts/gnr/mpc_fly.py gate --ckpt $O/r1/ema_200.pt --tids $O/r0/gate.json --group nominal --S 2 \
    --max_scenes 2 --min 0 --workers 4 --slots 8 --out $O/r1/gate
SPARROW_FRICTION_SCALE=2 $PY -u scripts/gnr/mpc_fly.py eval --ckpt $O/r1/ema_200.pt --tids $O/r0/unsolved.json \
    --group fric2 --S 2 --max_scenes 2 --workers 4 --slots 8 --out $O/r1/eval_fric2
$PY -u scripts/gnr/mpc_fly.py next --prev_rows $O/r0/rows.npz --prev_unsolved $O/r0/unsolved.json \
    --prev_eval $O/r1 --out $O/r1n
$PY -u scripts/gnr/mpc_fly.py report --fly $O
echo "smoke ok $(date)"
