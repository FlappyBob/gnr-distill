"""Is closed-loop success chaotic? Roll out a policy once on the test scenes, then replay each episode's exact commanded
keypoint sequence open-loop, unchanged and with small constant offsets. If tiny offsets flip the outcome, success
depends on contact details no policy can control at this precision.

MUJOCO_GL=egl SPARROW_FINGER_SCALE=1.1 python scripts/sim/chaos_test.py --run runs/night/D_lam01_s2 --out runs/sim/chaos/D_s2
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import flywheel as fw  # noqa: E402
from sparrowwam.sim import rollout  # noqa: E402


class ReplayCommands:
    """Replays recorded commanded keypoints (task['cmd'], (T,21,3)) with an optional constant offset task['off']."""
    def __init__(self, idx, H=16):
        self.idx, self.H = idx, H         # same keypoint subset as the policy, so the IK problem is identical

    def predict(self, obs_list, tasks):
        out = []
        for ob, t in zip(obs_list, tasks):
            c = t['cmd']
            fr = np.minimum(ob['steps'] + np.arange(self.H), len(c) - 1)
            out.append(c[fr][:, self.idx] + t.get('off', 0.0))
        return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=64)
    ap.add_argument('--reps', type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    data = dict(np.load(f'{fw.REPO}/data/dexycb_proc/dexycb.npz'))
    tasks = rollout.make_tasks(data, fw.TEST)
    tasks = [t for t in tasks for _ in range(2)]
    model, args = fw.load_run(a.run)
    pol = rollout.PolicyAdapter(model, args['route'], data['can_pts'], steps=2)
    res = rollout.run_rollouts(pol, tasks, n_workers=a.workers, exec_k=4, history='intent', render=False,
                               log=lambda m: None)
    base = np.array([r['success'] for r in res])
    rep_tasks, tag = [], []
    for i, (t, r) in enumerate(zip(tasks, res)):
        cmd = r['human_kp']
        for name, mag in (('exact', 0.0), ('1mm', 0.001), ('3mm', 0.003), ('10mm', 0.01)):
            for k in range(1 if mag == 0 else a.reps):
                d = rng.normal(0, 1, 3); d[2] = 0; d = mag * d / (np.linalg.norm(d) + 1e-9)
                rep_tasks.append(dict(t, cmd=cmd, off=d)); tag.append((i, name))
    rr = rollout.run_rollouts(ReplayCommands(pol.idx), rep_tasks, n_workers=a.workers, exec_k=4, history='intent',
                              render=False, log=lambda m: None)
    out = dict(policy_sr=float(base.mean()))
    for name in ('exact', '1mm', '3mm', '10mm'):
        s_on_succ = [r['success'] for r, (i, n) in zip(rr, tag) if n == name and base[i]]
        s_on_fail = [r['success'] for r, (i, n) in zip(rr, tag) if n == name and not base[i]]
        out[name] = dict(sr_given_policy_success=float(np.mean(s_on_succ)), sr_given_policy_fail=float(np.mean(s_on_fail)))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(a.out, 'chaos.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
