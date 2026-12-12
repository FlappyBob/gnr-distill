#!/bin/bash
#SBATCH --job-name=gnr-mpc-smoke
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# Smoke for the small DIAL-MPC study. Pass criterion (exit 1 otherwise): the friction knob reaches simpool
# (scale 2 -> friction 3.0), both tiny runs (fric2, pose; 2 scenes, 8 candidates x 2 iterations) finish with finite costs.
export MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_THREADS=4
PY=/scratch/sy3535/envs/sparrowwam/bin/python
cd /scratch/sy3535/code/GNR
OUT=/scratch/sy3535/code/GNR/out/mpc_smoke
rm -rf $OUT
echo "start $(date) host $(hostname)"
SPARROW_FRICTION_SCALE=2 $PY -c "from sparrowwam.tracker import simpool as s; assert abs(s.PHYS['friction'] - 3.0) < 1e-9, s.PHYS; print('friction knob ok', s.PHYS)" || exit 1
SPARROW_FRICTION_SCALE=2 $PY -u scripts/gnr/mpc_dial.py --setting fric2 --n_scenes 2 --n 8 --iters 2 --workers 4 --slots 8 --out $OUT/fric2_s0 || exit 1
$PY -u scripts/gnr/mpc_dial.py --setting pose --n_scenes 2 --n 8 --iters 2 --workers 4 --slots 8 --out $OUT/pose_s0 || exit 1
$PY - <<'EOF' || exit 1
import json, math
for k in ('fric2_s0', 'pose_s0'):
    s = json.load(open(f'/scratch/sy3535/code/GNR/out/mpc_smoke/{k}/summary.json'))
    assert all(math.isfinite(h['cost']) for h in s['history']), s
    print(k, s['history'][-1])
EOF
echo "smoke ok $(date)"
