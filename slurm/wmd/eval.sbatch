#!/bin/bash
#SBATCH --account=torch_pr_52_general
#SBATCH --time=01:30:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40s:1
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# 32 GNR samples per clip, open loop, on all 140 held-out clips + 140 training clips.
set -euo pipefail
cd /scratch/sy3535/code/GNR
/scratch/sy3535/envs/supergrasp/bin/python scripts/gnr/wm/wmd.py eval --data out/wmd/data --ckpt out/wmd/gnr_$ARM/ema.pt --out out/wmd/data/eval_$ARM.json --K 32 --repeats 8
