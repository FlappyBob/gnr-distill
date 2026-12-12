#!/bin/bash
#SBATCH --account=torch_pr_52_general
#SBATCH --time=01:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40s:1
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# GNR (sigma 1) on replay-verified WM-policy successes of training clips; ARM=all|k1; 40 min wall budget.
set -euo pipefail
cd /scratch/sy3535/code/GNR
/scratch/sy3535/envs/supergrasp/bin/python scripts/gnr/wm/wmd.py train --data out/wmd/data --out out/wmd/gnr_$ARM --arm $ARM --minutes 40
