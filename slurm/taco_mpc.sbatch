#!/bin/bash
#SBATCH --job-name=gnr-taco-mpc
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --cpus-per-task=17
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-63%40
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%A_%a.out
# DIAL-MPC on the TACO references (2026-12-01), 8 iterations x 64 candidates per scene (as on DexYCB):
#   0-47   train split, seed i/16, shard i%16 of 16, keeps up to 32 successes per scene -> GNR training labels
#   48-55  val split, seed 0, shard of 8      -> MPC baseline (success and cost) on new clips of seen tools
#   56-63  test split, seed 0, shard of 8     -> MPC baseline on held-out tools
# Output out/taco/mpc/<split>_s<seed>/shard<k>/{result.npz,summary.json}; skips existing results.
export GNR_DATA=taco MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_THREADS=1
PY=/scratch/sy3535/envs/sparrowwam/bin/python
i=$SLURM_ARRAY_TASK_ID
if [ $i -lt 48 ]; then SPLIT=train; SEED=$((i / 16)); SHARD=$((i % 16)); NS=16; KS=32
elif [ $i -lt 56 ]; then SPLIT=val; SEED=0; SHARD=$((i - 48)); NS=8; KS=0
else SPLIT=test; SEED=0; SHARD=$((i - 56)); NS=8; KS=0; fi
OUT=/scratch/sy3535/code/GNR/out/taco/mpc/${SPLIT}_s${SEED}/shard$SHARD
cd /scratch/sy3535/code/GNR
echo "start $(date) host $(hostname) $SPLIT seed $SEED shard $SHARD/$NS"
if [ -f $OUT/result.npz ]; then echo "result exists, skip"; exit 0; fi
$PY -u scripts/gnr/mpc_dial.py --setting nominal --split $SPLIT --opt_seed $SEED --n_scenes 0 --shard $SHARD \
    --n_shards $NS --n 64 --iters 8 --workers 16 --slots 32 --max_models 4 --save_succ $KS --out $OUT
rc=$?
echo "end $(date) rc $rc"
exit $rc
