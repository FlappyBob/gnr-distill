#!/bin/bash
#SBATCH --job-name=gnr-mpc-summary
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
cd /scratch/sy3535/code/GNR
/scratch/sy3535/envs/sparrowwam/bin/python -u scripts/gnr/mpc_summary.py /scratch/sy3535/code/GNR/out/mpc_small
