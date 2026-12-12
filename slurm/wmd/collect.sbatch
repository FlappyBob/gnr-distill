#!/bin/bash
#SBATCH --job-name=wmd-collect
#SBATCH --account=torch_pr_52_general
#SBATCH --time=02:30:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40s:1
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# All 1846 TACO-L clips, 3 passes x 2 worlds: 1 clean + 5 action-noise (sigma 0.1) WM-policy rollouts per clip, each replayed open loop.
set -euo pipefail
cd /scratch/sy3535/code/GNR
/scratch/sy3535/envs/supergrasp/bin/python scripts/gnr/wm/wmd.py collect --out out/wmd/data --passes 3 --repeats 2 --sigma 0.1 --gate 0.5
