#!/bin/bash
#SBATCH --job-name=gnr-mpc-small
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%A_%a.out
# Small DIAL-MPC study: 80 original training scenes x 4 settings x 2 optimiser seeds, 64 candidates x 8 iterations.
# Array element i: setting SETTINGS[i], seed i % 2. Skips an element whose result exists.
export MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_THREADS=4
PY=/scratch/sy3535/envs/sparrowwam/bin/python
SETTINGS=(nominal nominal pose pose fric05 fric05 fric2 fric2)
FR=(1 1 1 1 0.5 0.5 2 2)
i=$SLURM_ARRAY_TASK_ID
SET=${SETTINGS[$i]}; SEED=$((i % 2))
export SPARROW_FRICTION_SCALE=${FR[$i]}
OUT=/scratch/sy3535/code/GNR/out/mpc_small/${SET}_s${SEED}
cd /scratch/sy3535/code/GNR
echo "start $(date) host $(hostname) setting $SET seed $SEED friction x$SPARROW_FRICTION_SCALE"
if [ -f $OUT/result.npz ]; then echo "result exists, skip"; exit 0; fi
$PY -u scripts/gnr/mpc_dial.py --setting $SET --opt_seed $SEED --n_scenes 80 --n 64 --iters 8 \
    --workers 16 --slots 32 --max_models 4 --out $OUT
rc=$?
echo "end $(date) rc $rc maxrss $(sstat -n -j $SLURM_JOB_ID.batch -o MaxRSS 2>/dev/null)"
exit $rc
