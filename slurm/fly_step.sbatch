#!/bin/bash
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# One step of the MPC -> GNR flywheel (scripts/gnr/mpc_fly.py), selected by STEP (and ROUND), CPU only:
#   rows    out/fly/r0 from out/mpc_large
#   train   GNR on out/fly/r{ROUND-1}*/rows.npz (round 1: r0, round 2: r1n), 8000 steps -> out/fly/r{ROUND}
#   gate    round-1 model must reproduce >= 30% of 100 MPC-solved nominal training scenes (S 16), else exit 1
#   eval    array 0-4 = groups nominal fric05 fric15 fric2 pose, S 64 on the group's unsolved scenes at its friction
#   next    round-2 rows (r0 rows + <= 8 GNR successes per scene) and unsolved lists -> out/fly/r1n
#   report  out/fly/report.json
set -e
export MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu
PY=/scratch/sy3535/envs/sparrowwam/bin/python
cd /scratch/sy3535/code/GNR
F=out/fly
echo "start $(date) host $(hostname) step $STEP round $ROUND task ${SLURM_ARRAY_TASK_ID:-}"
prev() { [ "$ROUND" = 1 ] && echo $F/r0 || echo $F/r1n; }
case $STEP in
rows)
    $PY -u scripts/gnr/mpc_fly.py rows --mpc out/mpc_large --out $F/r0 ;;
train)
    export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
    N=$(cat $F/train_steps 2>/dev/null || echo 8000)          # set from the smoke's measured CPU speed
    $PY -u scripts/gnr/train_gnr.py --data $(prev)/rows.npz --steps $N --save_at $N --out $F/r$ROUND
    cp $F/r$ROUND/ema_$N.pt $F/r$ROUND/final.pt ;;
gate)
    export TORCH_THREADS=8 OMP_NUM_THREADS=8
    $PY -u scripts/gnr/mpc_fly.py gate --ckpt $F/r1/final.pt --tids $F/r0/gate.json --group nominal --S 16 \
        --min 0.3 --out $F/r1/gate ;;
eval)
    export TORCH_THREADS=8 OMP_NUM_THREADS=8
    G=(nominal fric05 fric15 fric2 pose); FR=(1 0.5 1.5 2 1)
    g=${G[$SLURM_ARRAY_TASK_ID]}
    export SPARROW_FRICTION_SCALE=${FR[$SLURM_ARRAY_TASK_ID]}
    [ -f $F/r$ROUND/eval_$g.json ] && { echo "exists, skip"; exit 0; }
    $PY -u scripts/gnr/mpc_fly.py eval --ckpt $F/r$ROUND/final.pt --tids $(prev)/unsolved.json --group $g \
        --S 64 --seed $ROUND --out $F/r$ROUND/eval_$g ;;
next)
    $PY -u scripts/gnr/mpc_fly.py next --prev_rows $F/r0/rows.npz --prev_unsolved $F/r0/unsolved.json \
        --prev_eval $F/r1 --cap 8 --out $F/r1n ;;
report)
    $PY -u scripts/gnr/mpc_fly.py report --fly $F ;;
esac
echo "end $(date)"
