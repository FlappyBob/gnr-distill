#!/bin/bash
#SBATCH --job-name=wmd-more
#SBATCH --account=torch_pr_52_tandon_priority
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# One allocation (A100 queue ~9 h). set -e: any failing step ends the job.
# smoke gate (24 clips: replay must reproduce >= 50% of policy successes; 2-clip demo incl. EGL render; tiny bench)
# -> bench (policy loop vs replay, per trajectory, batch 1/32/256/1846) -> demo videos (8 clips)
# -> collect 8 passes x 2 repeats on all 1846 clips, sigma 0.05/0.1/0.2 cycled. No GNR training (user reviews first).
set -euo pipefail
cd /scratch/sy3535/code/GNR
W="/scratch/sy3535/envs/supergrasp/bin/python scripts/gnr/wm/wmd.py"
S=out/wmd/smoke2; rm -rf $S
$W collect --out $S/data --max_clips 24 --passes 2 --repeats 2 --sigmas 0.05 0.2 --gate 0.5
$W demo --out $S/demo --n 2
$W bench --out $S/bench.json --sizes 1 4
ls $S/demo/videos/policy_replay/*.mp4
echo SMOKE PASS
$W bench --out out/wmd/bench.json
$W demo --out out/wmd/demo --n 8
$W collect --out out/wmd/data8 --passes 8 --repeats 2 --sigmas 0.05 0.1 0.2 --gate 0.5
echo ALL DONE
date
