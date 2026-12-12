#!/bin/bash
#SBATCH --job-name=wmd-all
#SBATCH --account=torch_pr_52_tandon_priority
#SBATCH --gres=gpu:a100:1
#SBATCH --time=03:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# One allocation (GPU queue ~5 h): smoke gate on 24 clips (replay must reproduce >= 50% of policy successes, set -e
# stops on any failure) -> collect all clips (1 clean + 3 noisy per clip) -> train GNR arm all 35 min -> eval -> report.
set -euo pipefail
cd /scratch/sy3535/code/GNR
W="/scratch/sy3535/envs/supergrasp/bin/python scripts/gnr/wm/wmd.py"
S=out/wmd/smoke; rm -rf $S
$W collect --out $S/data --max_clips 24 --passes 1 --repeats 2 --gate 0.5
$W train --data $S/data --out $S/gnr --minutes 2 --steps 300
$W eval --data $S/data --ckpt $S/gnr/ema.pt --out $S/data/eval_smoke.json --K 4 --repeats 2 --max_clips 8
echo SMOKE PASS
$W collect --out out/wmd/data --passes 2 --repeats 2 --sigma 0.1 --gate 0.5
$W train --data out/wmd/data --out out/wmd/gnr_all --arm all --minutes 35
$W eval --data out/wmd/data --ckpt out/wmd/gnr_all/ema.pt --out out/wmd/data/eval_all.json --K 32 --repeats 8
$W report --data out/wmd/data
