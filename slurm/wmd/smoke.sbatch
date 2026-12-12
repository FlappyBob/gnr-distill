#!/bin/bash
#SBATCH --job-name=wmd-smoke
#SBATCH --account=torch_pr_52_general
#SBATCH --time=00:50:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40s:1
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# Gate: end-to-end on 24 clips; open-loop replay must reproduce >= 50% of the policy's successes, else exit 1.
set -euo pipefail
cd /scratch/sy3535/code/GNR
PY=/scratch/sy3535/envs/supergrasp/bin/python
W="$PY scripts/gnr/wm/wmd.py"
S=out/wmd/smoke
rm -rf $S
$W collect --out $S/data --max_clips 24 --passes 1 --repeats 2 --gate 0.5
$W train --data $S/data --out $S/gnr --minutes 2 --steps 300
$W eval --data $S/data --ckpt $S/gnr/ema.pt --out $S/data/eval_smoke.json --K 4 --repeats 2 --max_clips 8
$W report --data $S/data
echo SMOKE PASS
