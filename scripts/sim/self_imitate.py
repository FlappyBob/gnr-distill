"""Self-imitation check: collect the policy's own successes on the train scenes, fine-tune on those alone (no DexYCB
windows), and measure train- and test-scene success. Tells whether filtered BC can sharpen the policy at all.

MUJOCO_GL=egl SPARROW_FINGER_SCALE=1.1 python scripts/sim/self_imitate.py --init runs/night/D_lam01_s2 --out runs/selfimit/D_s2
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


def evaluate(run, split, repeats, out, workers):
    if not os.path.exists(os.path.join(out, 'eval.json')):
        subprocess.run([fw.PY, '-W', 'ignore', f'{fw.REPO}/scripts/sim/policy_eval.py', '--run', run, '--split', split,
                        '--out', out, '--steps', '2', '--exec_k', '4', '--repeats', str(repeats), '--videos', '0',
                        '--workers', str(workers)], check=True, capture_output=True)
    return json.load(open(os.path.join(out, 'eval.json')))['summary']['success']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--cap', type=int, default=4)
    ap.add_argument('--variants', default='1000:3e-5,3000:1e-4', help='fine-tune steps:lr pairs')
    ap.add_argument('--mix', default='fly_only', help="training split: 'fly_only' or 'train_fly'")
    ap.add_argument('--workers', type=int, default=64)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L = os.path.join(a.out, 'log.txt')
    data = dict(np.load(f'{fw.REPO}/data/dexycb_proc/dexycb.npz'))
    pk = os.path.join(a.out, 'seqs.pkl')
    if not os.path.exists(pk):
        tasks = [t for t in rollout.make_tasks(data, fw.TRAIN) for _ in range(a.samples)]
        res = fw.collect(a.init, 'D', tasks, 2, 4, 'intent', a.workers)
        seqs, _ = fw.episodes_to_sequences(tasks, res, 1, relabel=False)
        seqs = fw.cap_per_scene(seqs, a.cap)
        pickle.dump(seqs, open(pk, 'wb'))
        fw.log(f'collected {len(tasks)}: SR {np.mean([r["success"] for r in res]):.3f}, kept {len(seqs)} '
               f'over {len({s["name"].split("/", 1)[1] for s in seqs})} scenes', L)
    seqs = pickle.load(open(pk, 'rb'))
    npz = os.path.join(a.out, 'data.npz')
    fw.build_npz(f'{fw.REPO}/data/dexycb_proc/dexycb.npz', seqs, npz)
    base_tr = evaluate(a.init, 'train', 2, os.path.join(a.out, 'eval_init_train'), a.workers)
    fw.log(f'init: train SR {base_tr:.3f}', L)
    ck = torch.load(os.path.join(a.init, 'best.pt'), map_location='cpu')['args']
    for v in a.variants.split(','):
        steps, lr = v.split(':')
        out = os.path.join(a.out, f'ft_{a.mix}_{steps}_{lr}')
        if not os.path.exists(os.path.join(out, 'best.pt')):
            cmd = [fw.PY, f'{fw.REPO}/scripts/baselines/train_route.py', '--route', 'D', '--data', npz, '--out', out,
                   '--init', a.init, '--steps', steps, '--lr', lr, '--splits', f'{a.mix},val,test', '--select', 'last',
                   '--skip_test', '--eval_every', steps]
            for k in ('lam', 'd', 'layers', 'head_layers', 'horizon', 'anchor'):
                if ck.get(k) is not None:
                    cmd += [f'--{k}', str(ck[k])]
            subprocess.run(cmd, check=True, capture_output=True)
        tr = evaluate(out, 'train', 2, os.path.join(out, 'eval_train'), a.workers)
        te = evaluate(out, 'test', 5, os.path.join(out, 'eval_test'), a.workers)
        fw.log(f'{a.mix} {steps} steps lr {lr}: train SR {tr:.3f}, test SR {te:.3f}', L)


if __name__ == '__main__':
    main()
