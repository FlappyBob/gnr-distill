#!/usr/bin/env bash
# Route D with object-anchored outputs, 3 seeds (same recipe as runs/night/D_lam01_s*), plus a fine-tune recipe check.
cd /local_data/sy3535/code/SparrowWAM
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl SPARROW_FINGER_SCALE=1.1
PY="/local_data/sy3535/environment/sparrowwam/bin/python -W ignore"
for s in 0 1 2; do
  $PY scripts/baselines/train_route.py --route D --lam 0.1 --steps 20000 --seed $s --anchor object --skip_test \
      --out runs/anchor/D_obj_s$s > logs/anchor_D_obj_s$s.log 2>&1 &
done
$PY scripts/sim/finetune_verified.py --workers 48 --route D --init runs/night/D_lam01_s1 --source runs/aug/v2_fs11_K64/seqs.pkl \
    --max_per_scene 4 --dup 10 --ft_steps 8000 --steps 2 --repeats 5 --out runs/v2/D_s1_cap4_dup10 > logs/v2_D_s1_dup10.log 2>&1 &
wait
echo ALL_DONE
