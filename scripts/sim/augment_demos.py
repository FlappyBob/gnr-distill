"""Physics-verified demo augmentation: replay every train-scene human demo under K random perturbations (hand path
shift, approach rotation about the object, finger tightening) through the same controller; keep the successes.

MUJOCO_GL=egl python scripts/sim/augment_demos.py --K 16 --out runs/aug/v0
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
    ap.add_argument('--out', required=True)
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--sigma_p', type=float, default=0.015)
    ap.add_argument('--sigma_rz', type=float, default=0.25)
    ap.add_argument('--sf_lo', type=float, default=0.85)
    ap.add_argument('--sf_hi', type=float, default=1.0)
    ap.add_argument('--split', default='train')
    ap.add_argument('--workers', type=int, default=96)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    data = dict(np.load(f'{fw.REPO}/data/dexycb_proc/dexycb.npz'))
    base = rollout.make_tasks(data, dict(train=fw.TRAIN, val=fw.VAL, test=fw.TEST)[a.split])
    tasks = []
    for t in base:
        for k in range(a.K):
            if k == 0:
                pert = None
            else:
                dp = rng.normal(0, a.sigma_p, 3); dp[2] = abs(dp[2]) * 0.5
                pert = dict(dp=dp, rz=float(rng.normal(0, a.sigma_rz)), sf=float(rng.uniform(a.sf_lo, a.sf_hi)))
            tt = dict(t, perturb=pert)
            if pert:
                tt['hist'] = rollout.perturb_keypoints(t['hist'], pert, t['objects'][t['target']][1][:3, 3])
            tasks.append(tt)
    res = rollout.run_rollouts(rollout.GTPolicy(data), tasks, n_workers=a.workers, exec_k=4, history='intent',
                               render=False, log=lambda m: None)
    succ = np.array([r['success'] for r in res]).reshape(len(base), a.K)
    seqs, st = fw.episodes_to_sequences(tasks, res, 50, relabel=False)
    import pickle
    pickle.dump(seqs, open(os.path.join(a.out, 'seqs.pkl'), 'wb'))
    summ = dict(n_scenes=len(base), K=a.K, sr_identity=float(succ[:, 0].mean()), sr_perturbed=float(succ[:, 1:].mean()),
                coverage_identity=float(succ[:, 0].mean()), coverage_any=float((succ.sum(1) > 0).mean()),
                kept=len(seqs), per_scene=succ.sum(1).tolist(), cfg=vars(a))
    json.dump(summ, open(os.path.join(a.out, 'aug.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k not in ('per_scene', 'cfg')}))


if __name__ == '__main__':
    main()
