#!/bin/bash
#SBATCH --job-name=wmd-report
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --time=00:10:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
set -euo pipefail
cd /scratch/sy3535/code/GNR
/scratch/sy3535/envs/supergrasp/bin/python scripts/gnr/wm/wmd.py report --data out/wmd/data
