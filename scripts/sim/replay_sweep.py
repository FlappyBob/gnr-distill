"""GT replay success for a list of controller settings (env-var driven), e.g. finger opening.

MUJOCO_GL=egl python scripts/sim/replay_sweep.py --split train --key finger_scale --values 1.0 1.05 1.1
"""
import argparse
import json
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import flywheel as fw  # noqa: E402
from sparrowwam.sim import rollout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='train')
    ap.add_argument('--key', default='finger_scale')
    ap.add_argument('--values', type=float, nargs='+')
    ap.add_argument('--workers', type=int, default=96)
    a = ap.parse_args()
    data = dict(np.load(f'{fw.REPO}/data/dexycb_proc/dexycb.npz'))
    tasks = rollout.make_tasks(data, dict(train=fw.TRAIN, val=fw.VAL, test=fw.TEST)[a.split])
    for v in a.values:
        res = rollout.run_rollouts(rollout.GTPolicy(data), tasks, n_workers=a.workers, exec_k=4, history='intent',
                                   ctrl_cfg={a.key: v}, render=False, log=lambda m: None)
        s = np.array([r['success'] for r in res])
        print(json.dumps(dict(split=a.split, key=a.key, value=v, sr=float(s.mean()), n=len(s),
                              arm=float(np.mean([r['arm_hits'] > 0 for r in res])))), flush=True)


if __name__ == '__main__':
    main()
