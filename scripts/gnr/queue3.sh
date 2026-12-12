#!/bin/bash
# After queue2: CEM baseline (val, test) and GNR at S = 256 on test with the checkpoint chosen on val pass@64.
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
CAP=/home/sy3535/.local/bin/capped
O=runs/gnr
while [ ! -f $O/DONE ]; do sleep 30; done
for s in val test; do
  [ -f $O/base/cem_$s/summary.json ] || $CAP -m 120G $PY scripts/gnr/cem_gnr.py --split $s --out $O/base/cem_$s > $O/base/cem_$s.log 2>&1
done
best=$($PY - <<'EOF'
import json, glob, os
c = []
for f in glob.glob('runs/gnr/*/val_*/summary.json'):
    d = json.load(open(f)); c.append((d['pass']['64'], d['ckpt']))
print(max(c)[1])
EOF
)
echo "best on val: $best" > $O/best_ckpt.txt
[ -f $O/best_test_S256/summary.json ] || $CAP -m 120G $PY scripts/gnr/eval_gnr.py --workers 16 --method gnr --ckpt $best \
  --split test --S 256 --out $O/best_test_S256 2>&1 | grep '^{' >> $O/evals.log
touch $O/DONE3
