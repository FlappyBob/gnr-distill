#!/usr/bin/env bash
# ev.sh NAME [policy_eval args...] -> one-line summary (SR, se, arm-hit rate, chunk discontinuity)
cd /local_data/sy3535/code/SparrowWAM
n=$1; shift
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-7} MUJOCO_GL=egl /local_data/sy3535/environment/sparrowwam/bin/python -W ignore \
  scripts/sim/policy_eval.py --split ${SPLIT:-test} --out runs/sim/exp/$n --workers ${W:-96} --videos 0 "$@" 2>&1 | grep '^{' | \
  python3 -c "import json,sys; r=json.loads(sys.stdin.read()); print('$n', 'SR %.3f +- %.3f  arm %.2f  disc %.2fcm' % (r['success'], r['success_se'], r['arm_hit_rate'], r['disc_cm']))"
