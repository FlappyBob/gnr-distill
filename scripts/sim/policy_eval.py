"""Evaluate a trained route in closed loop in MuJoCo on DexYCB scenes (right-hand sequences).

MUJOCO_GL=egl python scripts/sim/policy_eval.py --run runs/routeC/world01_s0 --split test --out runs/sim/policy/C_s0
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'baselines'))
from sparrowwam.sim import rollout  # noqa: E402
from eval_physics import load_run  # noqa: E402

SPLITS = dict(train=range(1, 8), val=[8], test=[9, 10])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--data', default='data/dexycb_proc/dexycb.npz')
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--exec_k', type=int, default=4)
    ap.add_argument('--steps', type=int, default=None, help='flow sampling steps (B/D)')
    ap.add_argument('--videos', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--history', default='intent', choices=['robot', 'intent'])
    ap.add_argument('--repeats', type=int, default=1, help='rollouts per test scene (stochastic policies)')
    ap.add_argument('--n_samples', type=int, default=1)
    ap.add_argument('--select', default=None, choices=[None, 'geom', 'critic', 'coherence'])
    ap.add_argument('--critic', default=None, help='critic.pt for --select critic')
    ap.add_argument('--succ_w', type=float, default=None, help='success-guidance weight (succ_cond models)')
    ap.add_argument('--rtc', type=float, default=0.0, help='route D: inpainting weight toward the previous chunk')
    ap.add_argument('--temp', type=float, default=1.0, help='route D: initial-noise scale')
    ap.add_argument('--blend', type=float, default=0.0, help='temporal ensembling weight on the previous chunk')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    data = dict(np.load(a.data))
    tasks = rollout.make_tasks(data, SPLITS[a.split])
    if a.limit:
        tasks = tasks[:a.limit]
    tasks = [t for t in tasks for _ in range(a.repeats)]
    model, args = load_run(a.run)
    critic = None
    if a.critic:
        from sparrowwam.wam.routes import SuccessCritic
        critic = SuccessCritic().cuda(); critic.load_state_dict(torch.load(a.critic)['model']); critic.eval()
    pol = rollout.PolicyAdapter(model, args['route'], data['can_pts'], steps=a.steps, succ_w=a.succ_w,
                                n_samples=a.n_samples, select=a.select, critic=critic, rtc=a.rtc, temp=a.temp)
    t0 = time.time()
    res = rollout.run_rollouts(pol, tasks, n_workers=a.workers, exec_k=a.exec_k, video_ids=set(range(a.videos)),
                               history=a.history, blend=a.blend)
    out = []
    for t, r in zip(tasks, res):
        out.append(dict(si=t['si'], name=t['name'], obj=t['objects'][t['target']][0], success=r['success'],
                        max_lift=r['max_lift'], final_lift=r['final_lift'], arm_hits=r['arm_hits'],
                        disc=r['disc']))
        if r.get('frames') and not os.path.exists(os.path.join(a.out, 'videos', f"{t['si']:04d}_ok.mp4")):
            import imageio
            os.makedirs(os.path.join(a.out, 'videos'), exist_ok=True)
            imageio.mimsave(os.path.join(a.out, 'videos', f"{t['si']:04d}_{'ok' if r['success'] else 'fail'}.mp4"),
                            r['frames'], fps=30)
    succ = np.array([o['success'] for o in out]).reshape(-1, a.repeats)
    summ = dict(run=a.run, route=args['route'], n=len(out), success=float(succ.mean()),
                success_se=float(succ.mean(1).std() / np.sqrt(len(succ))), repeats=a.repeats,
                max_lift_cm=float(np.median([o['max_lift'] for o in out]) * 100),
                arm_hit_rate=float(np.mean([o['arm_hits'] > 0 for o in out])),
                disc_cm=float(np.mean([o['disc'] for o in out]) * 100), blend=a.blend, rtc=a.rtc, temp=a.temp, wall_s=time.time() - t0,
                exec_k=a.exec_k, steps=a.steps, history=a.history, n_samples=a.n_samples, select=a.select)
    json.dump(dict(summary=summ, results=out), open(os.path.join(a.out, 'eval.json'), 'w'), indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
