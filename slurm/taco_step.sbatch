#!/bin/bash
#SBATCH --account=torch_pr_52_general
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%A_%a.out
# One step of the GNR-on-TACO chain (2026-12-01), selected by STEP (ARM = gnr | bridge | reg):
#   rows     exit 1 unless >= 45 of the 48 train MPC shards exist; training rows (<= 8 saved successes per solved
#            run, 3 seeds) + gate list (100 MPC-solved training scenes) -> out/taco/r0
#   train    ARM gnr = flow source sigma 1 (the paper), bridge = sigma 0.3 (start near q_ref), reg = sigma 0
#            (deterministic, regression-like); 24000 steps on CPU, EMA checkpoints 8000 / 24000 -> out/taco/$ARM
#   eval     array 0-8 at ckpt 8k / 24k: gate (train scenes) 8k 24k | TACO val 8k 24k | TACO test 8k 24k |
#            DexYCB val 8k 24k | DexYCB test 24k; S 32 per scene -> out/taco/eval/${ARM}_<ckpt>_<set>
#   evalref  array 0-3: the DexYCB GNR (out/fly/r1/final.pt) on TACO val / test and DexYCB val / test
#   speed    (GPU job) sampling latency of the gnr 24k model on cuda and cpu -> out/taco/speed.json
#   report   out/taco/report.{json,md}
set -e
export GNR_DATA=taco MUJOCO_GL=disable GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 GNR_DEV=cpu
PY=/scratch/sy3535/envs/sparrowwam/bin/python
T=scripts/gnr/taco/taco.py
cd /scratch/sy3535/code/GNR
O=out/taco
echo "start $(date) host $(hostname) step $STEP arm ${ARM:-} task ${SLURM_ARRAY_TASK_ID:-}"
case $STEP in
rows)
    n=$(ls $O/mpc/train_s*/shard*/result.npz 2>/dev/null | wc -l)
    echo "train MPC shards: $n / 48"
    [ $n -ge 45 ] || { echo "too few MPC shards"; exit 1; }
    $PY -u $T rows --mpc $O/mpc --out $O/r0 --per_run 8 ;;
train)
    export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
    SIG=$(case $ARM in gnr) echo 1.0;; bridge) echo 0.3;; reg) echo 0.0;; esac)
    $PY -u scripts/gnr/train_gnr.py --data $O/r0/rows.npz --splits train --steps 24000 --save_at 8000,24000 \
        --src_sigma $SIG --out $O/$ARM ;;
eval)
    export TORCH_THREADS=8 OMP_NUM_THREADS=8
    i=$SLURM_ARRAY_TASK_ID
    SETS=(gate gate val val test test dexval dexval dextest); STS=(8000 24000 8000 24000 8000 24000 8000 24000 24000)
    set_=${SETS[$i]}; st=${STS[$i]}
    CK=$O/$ARM/ema_$st.pt; OUTP=$O/eval/${ARM}_$((st / 1000))k_$set_
    case $set_ in
    gate) $PY -u $T eval --ckpt $CK --split gate --tids $O/r0/gate.json --out $OUTP ;;
    val|test) $PY -u $T eval --ckpt $CK --split $set_ --out $OUTP ;;
    dexval) GNR_DATA=dexycb $PY -u $T eval --ckpt $CK --split val --out $OUTP ;;
    dextest) GNR_DATA=dexycb $PY -u $T eval --ckpt $CK --split test --out $OUTP ;;
    esac ;;
evalref)
    export TORCH_THREADS=8 OMP_NUM_THREADS=8
    CK=out/fly/r1/final.pt
    case $SLURM_ARRAY_TASK_ID in
    0) $PY -u $T eval --ckpt $CK --split val --out $O/eval/dexref_val ;;
    1) $PY -u $T eval --ckpt $CK --split test --out $O/eval/dexref_test ;;
    2) GNR_DATA=dexycb $PY -u $T eval --ckpt $CK --split val --out $O/eval/dexref_dexval ;;
    3) GNR_DATA=dexycb $PY -u $T eval --ckpt $CK --split test --out $O/eval/dexref_dextest ;;
    esac ;;
speed)
    export TORCH_THREADS=8 OMP_NUM_THREADS=8
    nvidia-smi --query-gpu=name --format=csv,noheader || true
    $PY -u $T speed --ckpt $O/gnr/ema_24000.pt --out $O/speed.json ;;
report)
    $PY -u $T report ;;
esac
echo "end $(date)"
