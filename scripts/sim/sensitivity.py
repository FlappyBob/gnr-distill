"""How precise must the hand be? GT replay on test scenes with (a) a constant hand-path offset of fixed magnitude in a
random horizontal direction, (b) per-chunk Gaussian jitter on every keypoint (mimics replanning noise), (c) finger
opening/closing about the palm.

MUJOCO_GL=egl python scripts/sim/sensitivity.py --out runs/sim/sensitivity
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import flywheel as fw  # noqa: E402
from sparrowwam.sim import rollout  # noqa: E402


class JitterGT(rollout.GTPolicy):
    def __init__(self, data, jitter, seed=0):
        super().__init__(data)
        self.jitter, self.rng = jitter, np.random.default_rng(seed)

    def predict(self, obs_list, tasks):
        kp = super().predict(obs_list, tasks)
        for i, t in enumerate(tasks):
            j = t.get('jitter', 0.0)
            if j:
                kp[i] = kp[i] + self.rng.normal(0, j, (1, 21, 3)) * np.array([1, 1, 0.5])
        return kp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--workers', type=int, default=96)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    data = dict(np.load(f'{fw.REPO}/data/dexycb_proc/dexycb.npz'))
    base = rollout.make_tasks(data, dict(train=fw.TRAIN, val=fw.VAL, test=fw.TEST)[a.split])
    conds = [('identity', {})] + [(f'offset_{c}cm', dict(off=c / 100)) for c in (0.5, 1, 2, 3)] + \
            [(f'jitter_{c}cm', dict(jit=c / 100)) for c in (0.5, 1, 2)] + \
            [(f'fingers_x{s}', dict(sf=s)) for s in (0.85, 0.92, 1.08)]
    tasks, tags = [], []
    for name, c in conds:
        for t in base:
            for r in range(a.repeats if name != 'identity' else 1):
                pert = None
                if 'off' in c:
                    th = rng.uniform(0, 2 * np.pi)
                    pert = dict(dp=c['off'] * np.array([np.cos(th), np.sin(th), 0.0]))
                if 'sf' in c:
                    pert = dict(sf=c['sf'])
                tt = dict(t, perturb=pert, jitter=c.get('jit', 0.0))
                if pert:
                    tt['hist'] = rollout.perturb_keypoints(t['hist'], pert, t['objects'][t['target']][1][:3, 3])
                tasks.append(tt); tags.append(name)
    res = rollout.run_rollouts(JitterGT(data, 0.0), tasks, n_workers=a.workers, exec_k=4, history='intent',
                               render=False, log=lambda m: None)
    out = {}
    for name, _ in conds:
        s = [r['success'] for r, g in zip(res, tags) if g == name]
        out[name] = dict(sr=float(np.mean(s)), n=len(s))
        print(name, round(out[name]['sr'], 3), len(s), flush=True)
    json.dump(out, open(os.path.join(a.out, 'sensitivity.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
