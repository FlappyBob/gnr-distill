#!/bin/bash
#SBATCH --job-name=wmd-more2
#SBATCH --account=torch_pr_52_general
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=03:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# Rerun of 25864158 (failed: no ffmpeg on compute nodes). Fix: GNR/bin/ffmpeg -> imageio_ffmpeg static binary.
# smoke gate (24 clips: replay must reproduce >= 50% of policy successes; 2-clip demo incl. EGL render; tiny bench)
# -> demo videos (8 clips) -> bench (policy loop vs replay, batch 1/32/256/1846)
# -> collect 8 passes x 2 repeats on all 1846 clips, sigma 0.05/0.1/0.2 cycled. No GNR training (user reviews first).
set -euo pipefail
export PATH=/scratch/sy3535/code/GNR/bin:$PATH
cd /scratch/sy3535/code/GNR
command -v ffmpeg
W="/scratch/sy3535/envs/supergrasp/bin/python scripts/gnr/wm/wmd.py"
S=out/wmd/smoke2; rm -rf $S
$W collect --out $S/data --max_clips 24 --passes 2 --repeats 2 --sigmas 0.05 0.2 --gate 0.5
$W demo --out $S/demo --n 2
$W bench --out $S/bench.json --sizes 1 4
ls $S/demo/videos/policy_replay/*.mp4
echo SMOKE PASS
$W demo --out out/wmd/demo --n 8
$W bench --out out/wmd/bench.json
$W collect --out out/wmd/data8 --passes 8 --repeats 2 --sigmas 0.05 0.1 0.2 --gate 0.5
echo ALL DONE
date
