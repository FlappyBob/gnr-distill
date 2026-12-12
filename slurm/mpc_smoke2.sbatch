#!/bin/bash
#SBATCH --job-name=gnr-mpc-smoke2
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# Gate for the o_friction knob. Pass criterion (exit 1 otherwise): the same tiny optimisation (2 scenes, 8 x 2,
# optimiser seed 0) gives different costs at friction x2 and x0.5 than at x1 (the first, geom-friction knob gave
# bit-identical results), and o_friction in a built worker scene equals 2.0 at scale 2.
export MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_THREADS=4
PY=/scratch/sy3535/envs/sparrowwam/bin/python
cd /scratch/sy3535/code/GNR
OUT=/scratch/sy3535/code/GNR/out/mpc_smoke2
rm -rf $OUT
echo "start $(date) host $(hostname)"
SPARROW_FRICTION_SCALE=2 $PY - <<'EOF' || exit 1
import numpy as np
from sparrowwam.sim import env as E
from sparrowwam.tracker import refs as RF, simpool
R = dict(np.load('/scratch/sy3535/code/SparrowWAM/runs/E_data/refs_fs1.1_aug4.npz', allow_pickle=True))
objs, k = RF.task_objects(R, int(np.where(R['split'] == 'train')[0][0]))
ep = E.Episode(objs, k, **simpool.PHYS)
ep.m.opt.o_friction[:2] = ep.m.opt.o_friction[:2] * simpool.FRICTION_SCALE
assert abs(ep.m.opt.o_friction[0] - 2.0) < 1e-9, ep.m.opt.o_friction
print('o_friction at scale 2:', ep.m.opt.o_friction)
EOF
$PY -u scripts/gnr/mpc_dial.py --setting nominal --n_scenes 2 --n 8 --iters 2 --workers 4 --slots 8 --out $OUT/nominal || exit 1
SPARROW_FRICTION_SCALE=2 $PY -u scripts/gnr/mpc_dial.py --setting fric2 --n_scenes 2 --n 8 --iters 2 --workers 4 --slots 8 --out $OUT/fric2 || exit 1
SPARROW_FRICTION_SCALE=0.5 $PY -u scripts/gnr/mpc_dial.py --setting fric05 --n_scenes 2 --n 8 --iters 2 --workers 4 --slots 8 --out $OUT/fric05 || exit 1
$PY - <<'EOF' || exit 1
import numpy as np
d = {k: np.load(f'/scratch/sy3535/code/GNR/out/mpc_smoke2/{k}/result.npz') for k in ('nominal', 'fric2', 'fric05')}
for k in ('fric2', 'fric05'):
    same = np.array_equal(d[k]['best_cost'], d['nominal']['best_cost'])
    print(k, 'best_cost', d[k]['best_cost'], 'nominal', d['nominal']['best_cost'], 'identical:', same)
    assert not same, f'{k} identical to nominal: friction knob inert'
EOF
echo "smoke2 ok $(date)"
