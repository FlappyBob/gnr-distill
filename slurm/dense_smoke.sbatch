#!/bin/bash
#SBATCH --job-name=gnr-dense-smoke
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# Gate for the dense-MPC chain (2026-12-01). Pass criterion (exit 1 otherwise):
#  1. mpc_dial.py --save_succ on 10 nominal scenes (64 x 3): saved counts = min(K, successes), solved <=> saved,
#     keys sorted, and >= 90% of the saved float16 successes still succeed when re-executed open loop
#  2. mpc_fly.py rows --per_run 4 gives exactly sum(min(4, n_saved)) rows; --per_run 0 gives best_ok.sum() rows
#  3. plumbing: 100 training steps on the k4 rows, gate eval (2 scenes, S 2) and fric2 eval (2 scenes) run
set -e
export MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 TORCH_THREADS=8
PY=/scratch/sy3535/envs/sparrowwam/bin/python
cd /scratch/sy3535/code/GNR
O=out/dense_smoke; rm -rf $O; mkdir -p $O
echo "start $(date) host $(hostname)"
$PY -u scripts/gnr/mpc_dial.py --setting nominal --n_scenes 0 --n_shards 35 --shard 0 --n 64 --iters 3 --save_succ 8 \
    --workers 16 --slots 32 --out $O/mpc/nominal_s0/shard0
$PY -u scripts/gnr/dense_check.py saved --res $O/mpc/nominal_s0/shard0/result.npz --min 0.9
$PY -u scripts/gnr/mpc_fly.py rows --mpc $O/mpc --out $O/k1/r0
$PY -u scripts/gnr/mpc_fly.py rows --mpc $O/mpc --out $O/k4/r0 --per_run 4
$PY - <<'EOF'
import numpy as np
O = 'out/dense_smoke'
d = np.load(f'{O}/mpc/nominal_s0/shard0/result.npz')
r1, r4 = np.load(f'{O}/k1/r0/rows.npz'), np.load(f'{O}/k4/r0/rows.npz')
e1, e4 = int(d['best_ok'].sum()), int(np.minimum(4, d['n_saved']).sum())
print('rows k1', len(r1['tid']), 'expect', e1, '| k4', len(r4['tid']), 'expect', e4)
assert len(r1['tid']) == e1 and len(r4['tid']) == e4 and e4 > 0
assert set(r4['tid'].tolist()) == set(d['scenes'][d['solved']].tolist())
assert np.isfinite(r4['U']).all() and r4['U'].shape[1:] == (104, 26)
print('rows ok')
EOF
$PY -u scripts/gnr/train_gnr.py --data $O/k4/r0/rows.npz --steps 100 --save_at 100 --out $O/k4/r1
$PY -u scripts/gnr/mpc_fly.py eval --ckpt $O/k4/r1/ema_100.pt --tids out/fly/r0/gate.json --group nominal --S 2 \
    --max_scenes 2 --workers 4 --slots 8 --out $O/k4/r1/gate_100
SPARROW_FRICTION_SCALE=2 $PY -u scripts/gnr/mpc_fly.py eval --ckpt $O/k4/r1/ema_100.pt --tids out/fly/r0/unsolved.json \
    --group fric2 --S 2 --max_scenes 2 --workers 4 --slots 8 --out $O/k4/r1/eval_100_fric2
$PY -u scripts/gnr/dense_check.py report --root $O --arms k4 --gate_steps 100 --eval_steps 100 > /dev/null
echo "smoke ok $(date)"
