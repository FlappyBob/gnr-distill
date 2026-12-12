#!/bin/bash
# Submit the GNR-on-TACO chain (2026-12-01, user-approved). The smoke job runs first on its own (run with SMOKE_ID=<id>
# to chain onto an already submitted smoke job): smoke -> MPC array -> rows -> train x3 -> eval x3 (+ GPU speed) ->
# report; the DexYCB-reference evals only need the smoke.
set -e
cd /scratch/sy3535/code/GNR
mkdir -p logs out/taco/eval
S=slurm
K="--kill-on-invalid-dep=yes"
sm=${SMOKE_ID:-$(sbatch --parsable $S/taco_smoke.sbatch)}
mpc=$(sbatch --parsable --dependency=afterok:$sm $K $S/taco_mpc.sbatch)
step() {  # name step arm cpus mem time dep [extra]
    sbatch --parsable -J gnr-taco-$1 --qos=cpu48 --export=ALL,STEP=$2,ARM=$3 --cpus-per-task=$4 --mem=$5 \
        --time=$6 --dependency=$7 $K ${@:8} $S/taco_step.sbatch
}
ref=$(step evalref evalref - 24 96G 02:00:00 afterok:$sm --array=0-3)
rows=$(step rows rows - 4 32G 00:30:00 afterany:$mpc)
ev=":$ref"
for arm in gnr bridge reg; do
    tr=$(step train-$arm train $arm 32 64G 14:00:00 afterok:$rows)
    e=$(step eval-$arm eval $arm 24 96G 02:00:00 afterok:$tr --array=0-8)
    echo "$arm train $tr eval $e"
    ev="$ev:$e"
    [ $arm = gnr ] && trg=$tr
done
spd=$(sbatch --parsable -J gnr-taco-speed --qos=gpu48 --gres=gpu:l40s:1 --export=ALL,STEP=speed --cpus-per-task=8 \
      --mem=32G --time=00:30:00 --dependency=afterok:$trg $K $S/taco_step.sbatch)
rep=$(sbatch --parsable -J gnr-taco-report --qos=cpu48 --export=ALL,STEP=report --cpus-per-task=2 --mem=16G \
      --time=00:20:00 --dependency=afterany$ev:$spd $S/taco_step.sbatch)
echo "smoke $sm mpc $mpc evalref $ref rows $rows speed $spd report $rep"
