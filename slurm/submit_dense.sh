#!/bin/bash
# Submit the dense-MPC chain (2026-12-01): smoke -> dense MPC array -> rows (k1/k8/k32) -> train x3 -> eval x3 -> report.
set -e
cd /scratch/sy3535/code/GNR
mkdir -p logs out/dense
S=slurm
K="--kill-on-invalid-dep=yes"
sm=$(sbatch --parsable $S/dense_smoke.sbatch)
mpc=$(sbatch --parsable --dependency=afterok:$sm $K $S/dense_mpc.sbatch)
step() {  # name step arm cpus mem time dep [extra]
    sbatch --parsable -J gnr-dense-$1 --export=ALL,STEP=$2,ARM=$3 --cpus-per-task=$4 --mem=$5 --time=$6 \
        --dependency=$7 $K ${@:8} $S/dense_step.sbatch
}
rows=$(step rows rows - 4 64G 01:30:00 afterany:$mpc)
ev=""
for arm in k1 k8 k32; do
    tr=$(step train-$arm train $arm 32 64G 10:00:00 afterok:$rows)
    e=$(step eval-$arm eval $arm 24 96G 02:00:00 afterok:$tr --array=0-12)
    echo "$arm train $tr eval $e"
    ev="$ev:$e"
done
rep=$(sbatch --parsable -J gnr-dense-report --export=ALL,STEP=report --cpus-per-task=2 --mem=8G \
      --time=00:20:00 --dependency=afterany$ev $S/dense_step.sbatch)
echo "smoke $sm mpc $mpc rows $rows report $rep"
