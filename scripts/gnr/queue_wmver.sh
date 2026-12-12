#!/bin/bash
cd /local_data/sy3535/code/SparrowWAM_E
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
while [ ! -f runs/gnr/rob/DONE ]; do sleep 30; done
for sp in val test; do
  [ -f runs/gnr/ver/sm_wm_$sp.json ] || /home/sy3535/.local/bin/capped -m 24G $PY scripts/gnr/wm_verify.py --wm runs/E_sm/v3/best.pt \
      --eval runs/gnr/fly/v0_${sp}64.npz --out runs/gnr/ver/sm_wm_$sp.json > runs/gnr/ver/sm_wm_$sp.log 2>&1
done
touch runs/gnr/ver/DONE_wmver
