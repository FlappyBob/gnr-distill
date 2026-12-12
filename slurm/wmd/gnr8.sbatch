#!/bin/bash
#SBATCH --job-name=wmd-gnr8
#SBATCH --account=torch_pr_52_general
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=06:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# GNR on the 8-pass WM data (out/wmd/data8: 15039 replay-verified rows, 1343 train clips). User go-ahead 2026-12-09.
# One allocation (queue ~12 h), set -e:
# smoke gate (500 steps + tiny eval must run and give a finite loss)
# -> train 30k steps (same budget as the 3916-row run 25565372; the training-cost number) -> eval pass@1..32, train + held out,
#    GNR speed on this L40S
# -> train 60k steps -> eval -> report.md
set -euo pipefail
cd /scratch/sy3535/code/GNR
P=/scratch/sy3535/envs/supergrasp/bin/python
W="$P scripts/gnr/wm/wmd.py"
D=out/wmd/data8
S=out/wmd/smoke_gnr8; rm -rf $S
$W train --data $D --out $S/ckpt --steps 500 --minutes 10
$P - <<EOF
import json, math, sys
h = json.load(open('$S/ckpt/history.json'))
print('smoke loss', h[-1])
sys.exit(0 if math.isfinite(h[-1]['loss']) else 1)
EOF
$W eval --data $D --ckpt $S/ckpt/ema.pt --out $S/eval_smoke.json --max_clips 8 --K 4 --repeats 4
echo SMOKE PASS
date
$W train --data $D --out out/wmd/gnr8_30k --steps 30000 --minutes 150
$W eval --data $D --ckpt out/wmd/gnr8_30k/ema.pt --out $D/eval_all30k.json
date
$W train --data $D --out out/wmd/gnr8_60k --steps 60000 --minutes 200
$W eval --data $D --ckpt out/wmd/gnr8_60k/ema.pt --out $D/eval_all60k.json
$W report --data $D
echo ALL DONE
date
