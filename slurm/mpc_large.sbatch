#!/bin/bash
#SBATCH --job-name=gnr-mpc-large
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --cpus-per-task=17
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --array=0-95%40
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%A_%a.out
# Medium-scale DIAL-MPC: all 350 original training scenes x 8 settings (friction x0.5/x1/x1.5/x2 on the original
# scene, pose = train_aug copies 0-3 at friction 1) x 3 optimiser seeds, 64 x 8 = 512 rollouts per run.
# Element i: setting SETS[i / 12], seed (i % 12) % 3, shard (i % 12) / 3 of 4 (~88 scenes). Skips existing results.
# (80-scene runs measured 65 GB MaxRSS, ~8 busy cores, 25-30 min.)
export MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_THREADS=1
PY=/scratch/sy3535/envs/sparrowwam/bin/python
SETS=(nominal fric05 fric15 fric2 pose pose pose pose)
FR=(1 0.5 1.5 2 1 1 1 1)
i=$SLURM_ARRAY_TASK_ID
j=$((i / 12)); r=$((i % 12)); SEED=$((r % 3)); SHARD=$((r / 3))
SET=${SETS[$j]}; COPY=$((j >= 4 ? j - 4 : 0))
NAME=$SET; [ $SET = pose ] && NAME=pose$COPY
export SPARROW_FRICTION_SCALE=${FR[$j]}
OUT=/scratch/sy3535/code/GNR/out/mpc_large/${NAME}_s${SEED}/shard$SHARD
cd /scratch/sy3535/code/GNR
echo "start $(date) host $(hostname) $NAME seed $SEED shard $SHARD friction x$SPARROW_FRICTION_SCALE"
if [ -f $OUT/result.npz ]; then echo "result exists, skip"; exit 0; fi
$PY -u scripts/gnr/mpc_dial.py --setting $SET --aug_copy $COPY --opt_seed $SEED --n_scenes 0 --shard $SHARD \
    --n_shards 4 --n 64 --iters 8 --workers 16 --slots 32 --max_models 4 --out $OUT
rc=$?
echo "end $(date) rc $rc"
exit $rc
