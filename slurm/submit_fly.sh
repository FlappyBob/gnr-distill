#!/bin/bash
# Submit the whole overnight chain (2026-11-22): smoke -> MPC array -> rows -> train r1 -> gate -> eval r1 -> next
# -> train r2 -> eval r2 -> report.
set -e
cd /scratch/sy3535/code/GNR
mkdir -p logs out/fly
S=slurm
K="--kill-on-invalid-dep=yes"
sm=$(sbatch --parsable $S/fly_smoke.sbatch)
mpc=$(sbatch --parsable --dependency=afterok:$sm $K $S/mpc_large.sbatch)
step() {  # name step round cpus mem time dep [extra]
    sbatch --parsable -J gnr-fly-$1 --export=ALL,STEP=$2,ROUND=$3 --cpus-per-task=$4 --mem=$5 --time=$6 \
        --dependency=$7 $K ${@:8} $S/fly_step.sbatch
}
rows=$(step rows rows 0 4 48G 00:45:00 afterany:$mpc)
tr1=$(step train1 train 1 32 48G 06:00:00 afterok:$rows)
gate=$(step gate gate 1 24 96G 01:30:00 afterok:$tr1)
ev1=$(step eval1 eval 1 24 96G 04:00:00 afterok:$gate --array=0-4)
nx=$(step next next 1 4 48G 00:45:00 afterok:$ev1)
tr2=$(step train2 train 2 32 48G 06:00:00 afterok:$nx)
ev2=$(step eval2 eval 2 24 96G 04:00:00 afterok:$tr2 --array=0-4)
rep=$(sbatch --parsable -J gnr-fly-report --export=ALL,STEP=report,ROUND=2 --cpus-per-task=2 --mem=8G \
      --time=00:20:00 --dependency=afterany:$ev2 $S/fly_step.sbatch)
echo "smoke $sm mpc $mpc rows $rows train1 $tr1 gate $gate eval1 $ev1 next $nx train2 $tr2 eval2 $ev2 report $rep"
