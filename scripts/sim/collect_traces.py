"""Roll out a policy on the train scenes (N samples each) and save critic traces.

MUJOCO_GL=egl python scripts/sim/collect_traces.py --run runs/night/D_lam01_s0 --steps 2 --samples 4 --out runs/critic/traces_D_s0.npz
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import flywheel as fw  # noqa: E402
from sparrowwam.sim import rollout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--route', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--samples', type=int, default=4)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--exec_k', type=int, default=4)
    ap.add_argument('--explore', type=float, default=0.0)
    ap.add_argument('--workers', type=int, default=96)
    a = ap.parse_args()
    import torch
    route = a.route or torch.load(os.path.join(a.run, 'best.pt'), map_location='cpu')['args']['route']
    data = dict(np.load(f'{fw.REPO}/data/dexycb_proc/dexycb.npz'))
    tasks = [t for t in rollout.make_tasks(data, fw.TRAIN) for _ in range(a.samples)]
    res = fw.collect(a.run, route, tasks, a.steps, a.exec_k, 'intent', a.workers, explore=a.explore)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fw.save_traces(tasks, res, a.out)
    sr = float(np.mean([r['success'] for r in res]))
    json.dump(dict(run=a.run, n=len(res), success=sr), open(a.out.replace('.npz', '.json'), 'w'))
    print('saved', a.out, 'episodes', len(res), 'SR', sr)


if __name__ == '__main__':
    main()
