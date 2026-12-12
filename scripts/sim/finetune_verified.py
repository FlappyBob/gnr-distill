"""Fine-tune a route on DexYCB + a set of simulator-verified sequences (no self-rollouts), then evaluate
(--no_eval: fine-tune only; used by matrix.py through finetune_ckpt.py).

sources: 'replay' (successful GT replays of train scenes), or a seqs.pkl from augment_demos.py
python scripts/sim/finetune_verified.py --route D --init runs/night/D_lam01_s0 --source replay --out runs/verified/D_s0_replay
"""
import argparse
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import flywheel as fw  # noqa: E402
from sparrowwam.sim import rollout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--route', required=True)
    ap.add_argument('--init', required=True)
    ap.add_argument('--source', required=True, help="'replay' or path to seqs.pkl")
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--exec_k', type=int, default=4)
    ap.add_argument('--ft_steps', type=int, default=4000)
    ap.add_argument('--ft_lr', type=float, default=1e-4)
    ap.add_argument('--dup', type=int, default=2)
    ap.add_argument('--max_per_scene', type=int, default=0, help='cap verified sequences per scene (0 = all)')
    ap.add_argument('--workers', type=int, default=64)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--no_eval', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = dict(np.load(f'{fw.REPO}/data/dexycb_proc/dexycb.npz'))
    if a.source == 'replay':
        tasks = rollout.make_tasks(data, fw.TRAIN)
        res = fw.collect('GT', a.route, tasks, None, a.exec_k, 'intent', a.workers)
        seqs, _ = fw.episodes_to_sequences(tasks, res, 0, relabel=False)
    else:
        seqs = pickle.load(open(a.source, 'rb'))
    if a.max_per_scene:
        cnt, keep = {}, []
        for s in seqs:
            k = s['name'].split('/', 1)[1]
            if cnt.get(k, 0) < a.max_per_scene:
                keep.append(s); cnt[k] = cnt.get(k, 0) + 1
        seqs = keep
    npz = os.path.join(a.out, 'data.npz')
    fw.build_npz(f'{fw.REPO}/data/dexycb_proc/dexycb.npz', seqs, npz, dup=a.dup)
    ck = torch.load(os.path.join(a.init, 'best.pt'), map_location='cpu')['args']
    cmd = [fw.PY, f'{fw.REPO}/scripts/baselines/train_route.py', '--route', a.route, '--data', npz, '--out',
           os.path.join(a.out, 'ckpt'), '--init', a.init, '--steps', str(a.ft_steps), '--lr', str(a.ft_lr),
           '--splits', 'train_fly,val,test', '--select', 'last', '--skip_test', '--eval_every', str(a.ft_steps)]
    for k in ('lam', 'd', 'layers', 'head_layers', 'cfg_drop', 'horizon', 'anchor'):
        if ck.get(k) is not None:
            cmd += [f'--{k}', str(ck[k])]
    for k in ('hand_cloud', 'aux', 'succ_cond'):
        if ck.get(k):
            cmd += [f'--{k}']
    subprocess.run(cmd, check=True, capture_output=True)
    if a.no_eval:
        return
    ev = fw.evaluate(os.path.join(a.out, 'ckpt'), a.route, a.steps, a.exec_k, 'intent', os.path.join(a.out, 'eval'),
                     workers=a.workers)
    scenes = len({s['name'].split('/', 1)[1] for s in seqs})
    out = dict(source=a.source, n_seqs=len(seqs), n_scenes=scenes, test=ev)
    json.dump(out, open(os.path.join(a.out, 'result.json'), 'w'), indent=1)
    print(f'{a.route} + {len(seqs)} verified seqs over {scenes} scenes -> test SR {ev["success"]:.3f} '
          f'(+-{ev.get("success_se", 0):.3f}, n={ev["n"]})')


if __name__ == '__main__':
    main()
