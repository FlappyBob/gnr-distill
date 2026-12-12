#!/bin/bash
#SBATCH --job-name=gnr-dense-mpc
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --cpus-per-task=17
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --array=0-95%40
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%A_%a.out
# Dense rerun of the 2026-11-22 DIAL-MPC study (mpc_large.sbatch, same settings, seeds and shards, so the optimisation
# should repeat) that also keeps up to 32 successful candidates per scene (--save_succ 32) -> out/mpc_dense.
# Element i: setting SETS[i / 12], seed (i % 12) % 3, shard (i % 12) / 3 of 4 (~88 scenes). Skips existing results.
# (11-22: ~35 min per element, ~65 GB MaxRSS.)
export MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_THREADS=1
PY=/scratch/sy3535/envs/sparrowwam/bin/python
SETS=(nominal fric05 fric15 fric2 pose pose pose pose)
FR=(1 0.5 1.5 2 1 1 1 1)
i=$SLURM_ARRAY_TASK_ID
j=$((i / 12)); r=$((i % 12)); SEED=$((r % 3)); SHARD=$((r / 3))
SET=${SETS[$j]}; COPY=$((j >= 4 ? j - 4 : 0))
NAME=$SET; [ $SET = pose ] && NAME=pose$COPY
export SPARROW_FRICTION_SCALE=${FR[$j]}
OUT=/scratch/sy3535/code/GNR/out/mpc_dense/${NAME}_s${SEED}/shard$SHARD
cd /scratch/sy3535/code/GNR
echo "start $(date) host $(hostname) $NAME seed $SEED shard $SHARD friction x$SPARROW_FRICTION_SCALE"
if [ -f $OUT/result.npz ]; then echo "result exists, skip"; exit 0; fi
$PY -u scripts/gnr/mpc_dial.py --setting $SET --aug_copy $COPY --opt_seed $SEED --n_scenes 0 --shard $SHARD \
    --n_shards 4 --n 64 --iters 8 --workers 16 --slots 32 --max_models 4 --save_succ 32 --out $OUT
rc=$?
echo "end $(date) rc $rc"
exit $rc
