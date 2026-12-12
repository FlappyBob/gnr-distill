#!/bin/bash
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%A_%a.out
# One step of the dense-MPC experiment (2026-12-01), selected by STEP (and ARM = k1 | k8 | k32), CPU only:
#   rows    exit 1 unless all 96 dense MPC shards exist; MPC reproducibility vs out/mpc_large -> out/dense/mpc_repro.json;
#           training rows per arm: k1 = best candidate per solved run, kN = up to N saved successes -> out/dense/kN/r0
#   train   GNR on out/dense/$ARM/r0/rows.npz, 24000 steps (constant LR, so the 8000-step EMA = a separate 8k run),
#           EMA checkpoints at 8000 / 16000 / 24000 -> out/dense/$ARM/r1
#   eval    array 0-12: 0-2 = reproduction on the 11-22 gate list (100 MPC-solved nominal scenes, S 64) at 8k/16k/24k;
#           3-7 / 8-12 = S 64 on the MPC-unsolved scenes of nominal fric05 fric15 fric2 pose at 8k / 24k
#   report  out/dense/report.json
set -e
export MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu
PY=/scratch/sy3535/envs/sparrowwam/bin/python
cd /scratch/sy3535/code/GNR
D=out/dense
echo "start $(date) host $(hostname) step $STEP arm ${ARM:-} task ${SLURM_ARRAY_TASK_ID:-}"
case $STEP in
rows)
    $PY -u scripts/gnr/dense_check.py repro --new out/mpc_dense --old out/mpc_large --expect 96 --out $D/mpc_repro.json
    $PY -u scripts/gnr/mpc_fly.py rows --mpc out/mpc_dense --out $D/k1/r0 --per_run 0
    $PY -u scripts/gnr/mpc_fly.py rows --mpc out/mpc_dense --out $D/k8/r0 --per_run 8
    $PY -u scripts/gnr/mpc_fly.py rows --mpc out/mpc_dense --out $D/k32/r0 --per_run 32 ;;
train)
    export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
    $PY -u scripts/gnr/train_gnr.py --data $D/$ARM/r0/rows.npz --steps 24000 --save_at 8000,16000,24000 \
        --out $D/$ARM/r1 ;;
eval)
    export TORCH_THREADS=8 OMP_NUM_THREADS=8
    G=(nominal fric05 fric15 fric2 pose); FR=(1 0.5 1.5 2 1)
    i=$SLURM_ARRAY_TASK_ID
    if [ $i -lt 3 ]; then
        ST=$((8000 * (i + 1)))
        O=$D/$ARM/r1/gate_$ST
        [ -f $O.json ] && { echo "exists, skip"; exit 0; }
        $PY -u scripts/gnr/mpc_fly.py eval --ckpt $D/$ARM/r1/ema_$ST.pt --tids out/fly/r0/gate.json --group nominal \
            --S 64 --seed 1 --out $O
    else
        k=$(((i - 3) % 5)); ST=$([ $i -lt 8 ] && echo 8000 || echo 24000)
        g=${G[$k]}; export SPARROW_FRICTION_SCALE=${FR[$k]}
        O=$D/$ARM/r1/eval_${ST}_$g
        [ -f $O.json ] && { echo "exists, skip"; exit 0; }
        $PY -u scripts/gnr/mpc_fly.py eval --ckpt $D/$ARM/r1/ema_$ST.pt --tids $D/$ARM/r0/unsolved.json --group $g \
            --S 64 --seed 1 --out $O
    fi ;;
report)
    $PY -u scripts/gnr/dense_check.py report --root $D --arms k1,k8,k32 --gate_steps 8000,16000,24000 \
        --eval_steps 8000,24000 ;;
esac
echo "end $(date)"
